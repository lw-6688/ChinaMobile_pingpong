from pathlib import Path
import json
import sys
import threading
import time
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/service")]

from server import EventFeed, SessionManager, Service, load_config


class FakeProc:
    def __init__(self):
        self.done = threading.Event()

    def wait(self, timeout=None):
        self.done.wait(timeout)
        return 0

    def terminate(self):
        self.done.set()


def make_config(tmp):
    config = load_config(None)
    config.update({"session_root": str(tmp), "privileged": False})
    return config


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class EventFeedTests(unittest.TestCase):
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
                self.assertTrue((Path(tmp) / manager.session_id).exists())
                self.assertEqual(feed.path, Path(tmp) / manager.session_id / "results" / "online.jsonl")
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
                    manager.ends_at = time.time() - 1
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
                self.assertEqual(env["SESSION_FRAMES"], str(30 * 60 * 30))
                self.assertEqual(env["SESSION_DIR"], str(manager.session_dir))
                self.assertEqual(command[0], "bash")
            finally:
                feed.close()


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
            try:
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
                request = Request(base + "/api/session/stop",
                                  data=b"{}", headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=5) as res:
                    self.assertEqual(json.loads(res.read())["ok"], True)
            finally:
                service.manager.stop()
                service.feed.close()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
