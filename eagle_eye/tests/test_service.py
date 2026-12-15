from pathlib import Path
import json
import sys
import threading
import time
import unittest
from urllib.request import build_opener, HTTPCookieProcessor, Request, ProxyHandler
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/service")]

from server import EventFeed, SessionManager, Service, load_config, set_password


class FakeProc:
    def __init__(self):
        self.done = threading.Event()

    def wait(self, timeout=None):
        self.done.wait(timeout)
        return 0

    def terminate(self):
        self.done.set()

    returncode = 1

    def poll(self):
        return self.returncode if self.done.is_set() else None


def make_config(tmp):
    config = load_config(None)
    config.update({"session_root": str(Path(tmp) / "sessions"), "deadline_poll": 0.02})
    return config


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class EventFeedTests(unittest.TestCase):
    def test_split_line_followed_by_complete_record(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feed"
            feed = EventFeed()
            feed.close()
            feed.set_path(path)
            rows = [json.dumps(dict(frame_id=i, x=34, y=15)).encode() for i in (10, 11)]
            with feed.condition:
                path.write_bytes(rows[0][:20])
                feed._parse()
                path.write_bytes(b"\n".join([rows[0], b"", b"?", b"null", rows[1], rows[1], b""]))
                feed._parse()
                feed._parse()
                self.assertEqual([e["frame_id"] for e in feed.events], [10, 11])
                self.assertEqual(feed.position, path.stat().st_size)
                self.assertEqual(feed.errors, 2)
                self.assertEqual(feed.since(1)[0]["total"], 2)

    def test_tail_tracks_partial_lines(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "online.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            feed = EventFeed(poll=0.02)
            try:
                feed.set_path(path)
                line = json.dumps({"video_id": "cam", "frame_id": 10, "x": 100, "y": 200}) + "\n"
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line[:20])
                time.sleep(0.1)
                self.assertEqual(feed.events, [])
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line[20:])
                self.assertTrue(wait_until(lambda: len(feed.events) == 1))
                event = feed.events[0]
                self.assertEqual(event["x"], 100)
                self.assertEqual(event["seq"], 1)
                self.assertEqual([e["seq"] for e in feed.since(0)], [1])
                self.assertEqual(feed.since(1), [])
            finally:
                feed.close()

    def test_sequence_keeps_growing_across_sessions(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            try:
                first = Path(tmp) / "a.jsonl"
                feed.set_path(first)
                first.write_text(json.dumps({"x": 1, "y": 1}) + "\n", encoding="utf-8")
                self.assertTrue(wait_until(lambda: len(feed.events) == 1))
                feed.set_path(Path(tmp) / "b.jsonl")
                second = Path(tmp) / "b.jsonl"
                second.write_text(json.dumps({"x": 2, "y": 2}) + "\n", encoding="utf-8")
                self.assertTrue(wait_until(lambda: len(feed.events) == 1 and feed.events[0]["x"] == 2))
                self.assertEqual(feed.events[0]["seq"], 2)
            finally:
                feed.close()


class SessionTests(unittest.TestCase):
    def test_extensions_crash_recovery_and_stale_controls(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed()
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            try:
                ok, first = manager.start(30)
                self.assertTrue(ok)
                proc, expiry, token = manager.proc, manager.ends_at, manager.token
                for invalid in (True, 0, 1.5, -3, "20", 151):
                    self.assertFalse(manager.extend(invalid, first)[0])
                self.assertTrue(manager.extend(150, first)[0])
                self.assertIs(proc, manager.proc)
                self.assertEqual(expiry + 9000, manager.ends_at)
                self.assertTrue(manager.allowed(token))
                proc.terminate()
                self.assertTrue(wait_until(lambda: manager.state == "idle"))
                self.assertTrue(manager.error)
                self.assertTrue(manager.start(15)[0])
                self.assertFalse(manager.allowed(token))
                self.assertNotEqual(manager.session_id, first)
                self.assertFalse(manager.stop(first)[0])
                self.assertFalse(manager.extend(10, first)[0])
                self.assertFalse(manager.error)
            finally:
                manager.close()
                feed.close()

    def test_waits_for_live_media_and_times_out_on_stall(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("sessions.media_ready", return_value=False) as ready:
            feed = EventFeed()
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            manager.require_media = True
            try:
                manager.start(15)
                self.assertIsNone(manager.ends_at)
                self.assertIsNone(manager.status()["watch_path"])
                (manager.session_dir / "health.json").write_text(
                    json.dumps({"processed": 5, "stream": {"written": 2}}))
                manager._check()
                self.assertEqual(manager.state, "starting")
                ready.return_value = True
                manager._check()
                self.assertEqual(manager.state, "running")
                ready.return_value = False
                manager.last_live -= 100
                manager._check()
                self.assertTrue(wait_until(lambda: manager.state == "idle"))
                self.assertTrue(manager.error)
            finally:
                manager.close()
                feed.close()

    def test_start_status_stop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            procs = []

            def runner(minutes):
                proc = FakeProc()
                procs.append(proc)
                return proc

            manager = SessionManager(make_config(tmp), feed, runner=runner)
            try:
                ok, message = manager.start(1)
                self.assertTrue(ok, message)
                self.assertEqual(manager.state, "running")
                self.assertEqual(manager.minutes, 1)
                self.assertTrue(manager.session_dir.exists())
                self.assertEqual(feed.path, manager.session_dir / "results" / "online.jsonl")
                status = manager.status()
                self.assertEqual(status["state"], "running")
                self.assertTrue(0 < status["remaining_s"] <= 60)
                ok, _ = manager.start(5)
                self.assertFalse(ok)
                ok, _ = manager.stop()
                self.assertTrue(ok)
                self.assertEqual(manager.state, "idle")
            finally:
                feed.close()

    def test_bad_minutes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            try:
                self.assertFalse(manager.start(0)[0])
                self.assertFalse(manager.start(999)[0])
            finally:
                feed.close()

    def test_deadline_stops_session(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            config = make_config(tmp)
            config.update({"grace_seconds": 0, "deadline_poll": 0.02})
            proc = FakeProc()
            manager = SessionManager(config, feed, runner=lambda m: proc)
            try:
                ok, _ = manager.start(1)
                self.assertTrue(ok)
                with manager.lock:
                    manager.ends_at = time.monotonic() - 1
                self.assertTrue(wait_until(lambda: manager.state == "idle", timeout=5))
                self.assertTrue(proc.done.is_set())
            finally:
                feed.close()

    def test_worker_env_frames(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            try:
                manager.session_dir = Path(tmp) / "s"
                manager.session_dir.mkdir()
                command, env = manager._worker_command(30)
                self.assertGreaterEqual(int(env["SESSION_FRAMES"]), 180 * 60 * 30)
                self.assertEqual(env["EAGLE_OVERLAY_MS"], "700")
                self.assertEqual(env["SESSION_DIR"], str(manager.session_dir))
                self.assertEqual(command[0], "bash")
                self.assertEqual(env["EAGLE_ANALYSIS"], "1")
                self.assertEqual(env["EAGLE_ANALYSIS_POSE_EVERY"], "15")
                self.assertEqual(env["EAGLE_ANALYSIS_TOPDOWN_EVERY"], "4")
                manager.config.update(worker_cpus="1,3-7", read_depth=12,
                                      analysis=dict(enabled=False, pose_every=20, topdown_every=6))
                command, env = manager._worker_command(30)
                self.assertEqual(command[:4], ["taskset", "-c", "1,3-7", "bash"])
                self.assertEqual(env["EAGLE_READ_DEPTH"], "12")
                self.assertEqual(env["EAGLE_ANALYSIS"], "0")
                self.assertEqual(env["EAGLE_ANALYSIS_POSE_EVERY"], "20")
                self.assertEqual(env["EAGLE_ANALYSIS_TOPDOWN_EVERY"], "6")
            finally:
                feed.close()

    def test_analysis_config_defaults_and_validation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"analysis": {"topdown_every": 5}}))
            config = load_config(path)
            self.assertEqual(config["analysis"], {"enabled": True, "pose_every": 15,
                                                  "topdown_every": 5})
            for invalid in ({"pose_every": 0}, {"topdown_every": 61}, {"enabled": "yes"}):
                path.write_text(json.dumps({"analysis": invalid}))
                with self.assertRaises(ValueError):
                    load_config(path)


class HttpTests(unittest.TestCase):
    def test_status_and_pages(self):
        import tempfile
        from http.server import ThreadingHTTPServer
        with tempfile.TemporaryDirectory() as tmp:
            service = Service(make_config(tmp), runner=lambda m: FakeProc())
            server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            urlopen = build_opener(ProxyHandler({}), HTTPCookieProcessor()).open
            def post(path, **data):
                with urlopen(Request(base + "/api/" + path, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"}), timeout=5) as res:
                    return json.load(res)

            try:
                password = "test-only-password"
                set_password(service.auth.path, password)
                for path in ["/api/status", "/api/events", "/api/events/sse"]:
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(base + path, timeout=3)
                    self.assertEqual(caught.exception.code, 401)
                with self.assertRaises(HTTPError):
                    post("session/start", minutes=15)
                with self.assertRaises(HTTPError):
                    post("login", password="bad")
                self.assertTrue(post("login", password=password)["ok"])
                with urlopen(base + "/api/status", timeout=5) as res:
                    self.assertEqual(res.status, 200)
                    payload = json.loads(res.read())
                    self.assertEqual(payload["state"], "idle")
                    self.assertEqual(payload["webrtc_port"], 8889)
                    self.assertEqual(payload["stream_path"], "eagle")
                with urlopen(base + "/view", timeout=5) as res:
                    self.assertEqual(res.status, 200)
                    self.assertIn("鹰眼", res.read().decode("utf-8"))
                with urlopen(base + "/admin", timeout=5) as res:
                    self.assertEqual(res.status, 200)
                request = Request(base + "/api/session/start",
                                  data=json.dumps({"minutes": 1}).encode(),
                                  headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=5) as res:
                    self.assertEqual(json.loads(res.read())["ok"], True)
                with urlopen(base + "/api/events?since=0", timeout=5) as res:
                    self.assertEqual(json.loads(res.read())["events"], [])
                info = service.manager.status()
                sid = info["session_id"]
                watch = base + info["watch_path"]
                with urlopen(watch + "status") as res:
                    self.assertNotIn("watch_path", json.load(res))
                feed = service.feed
                feed.path.parent.mkdir(parents=True)
                feed.path.write_bytes(b'{"frame_id":1,"x":300,"y":200}\n')
                self.assertTrue(wait_until(lambda: len(feed.events) == 1))
                analysis_path = feed.path.parent / "analysis.jsonl"
                rows = [
                    {"t": "meta", "video_id": "cam", "w": 1000, "h": 600, "fps": 30, "angle": "90"},
                    {"t": "table", "f": 0, "w": 1000, "h": 600,
                     "q": [[100, 100], [900, 100], [900, 500], [100, 500]]},
                    {"t": "track", "f": 1, "x": 300, "y": 200, "c": 0.9},
                ]
                analysis_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
                self.assertTrue(wait_until(lambda: service.manager.match.track_count == 1))
                with urlopen(watch + "analysis", timeout=3) as res:
                    snapshot = json.loads(res.read())
                    self.assertTrue(snapshot["ok"])
                    self.assertTrue(snapshot["table"]["ready"])
                    self.assertEqual(snapshot["stats"]["landings"], 1)
                    self.assertEqual(snapshot["landings"][0]["side"], "left")
                    self.assertEqual(len(snapshot["track"]), 1)
                with self.assertRaises(HTTPError) as caught:
                    urlopen(watch + "topdown.jpg", timeout=3)
                self.assertEqual(caught.exception.code, 404)
                (feed.path.parent / "topdown.jpg").write_bytes(b"\xff\xd8test")
                with urlopen(watch + "topdown.jpg", timeout=3) as res:
                    self.assertEqual(res.headers.get_content_type(), "image/jpeg")
                    self.assertEqual(res.read(), b"\xff\xd8test")
                with urlopen(base + "/api/analysis", timeout=5) as res:
                    self.assertTrue(json.loads(res.read())["ok"])
                with urlopen(watch + "events", timeout=3) as stream:
                    with feed.path.open("ab") as output:
                        output.write(b'{"frame_id":2,"x":11,"y":22}\n')
                    self.assertEqual(stream.readline(), b"id: 2\n")
                    self.assertEqual(json.loads(stream.readline()[6:])["total"], 2)
                reconnect = Request(watch + "events", headers={"Last-Event-ID": "1"})
                with urlopen(reconnect, timeout=3) as stream:
                    self.assertEqual(stream.readline(), b"id: 2\n")
                self.assertTrue(post("session/extend", session_id=sid, minutes=15)["ok"])
                self.assertEqual(service.manager.minutes, 16)
                self.assertTrue(post("session/stop", session_id=sid)["ok"])
                post("session/start", minutes=1)
                with self.assertRaises(HTTPError):
                    post("session/stop", session_id=sid)
                for path in ["status", "events", "analysis", "topdown.jpg", "index.m3u8"]:
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(watch + path, timeout=3)
                    self.assertEqual(caught.exception.code, 410)
                post("logout")
                with self.assertRaises(HTTPError):
                    post("session/stop", session_id=service.manager.session_id)
            finally:
                service.manager.stop()
                service.feed.close()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
