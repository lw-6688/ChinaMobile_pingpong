from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/service")]

import sessions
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


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class CloudConfigTests(unittest.TestCase):
    def test_cloud_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"cloud": {"url": "http://127.0.0.1:8090",
                                                  "token": "abc", "stride": 3,
                                                  "render_overlay": True}}))
            config = load_config(path)
            self.assertEqual(config["cloud"], {"url": "http://127.0.0.1:8090", "token": "abc",
                                               "stride": 3, "render_overlay": True,
                                               "timeout": 600})
            invalid = [
                {"url": "ftp://example"}, {"url": 5}, {"token": 5}, {"stride": 0},
                {"stride": True}, {"render_overlay": "yes"}, {"timeout": 0},
                {"timeout": 9999},
            ]
            for cloud in invalid:
                path.write_text(json.dumps({"cloud": cloud}))
                with self.assertRaises(ValueError):
                    load_config(path)


class RecordingTests(unittest.TestCase):
    def test_start_stop_recording_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            calls = []

            def fake_media(config, method, resource, payload=None, timeout=2.0):
                calls.append((method, resource, payload))
                return 200, {"status": "ok"}

            try:
                with patch.object(sessions, "media_request", side_effect=fake_media):
                    ok, sid = manager.start(15)
                    self.assertTrue(ok, sid)
                    self.assertTrue(manager.status()["cloud"]["configured"] is False)
                    ok, message = manager.start_recording(sid)
                    self.assertTrue(ok, message)
                    method, resource, payload = calls[-1]
                    self.assertEqual(method, "POST")
                    self.assertEqual(resource, "/v3/config/paths/add/" + manager.media_path)
                    self.assertTrue(payload["record"])
                    self.assertEqual(payload["recordSegmentDuration"], "4h")
                    self.assertTrue(payload["recordPath"].startswith(
                        str(manager.session_dir / "recording")))
                    self.assertIn("%z", payload["recordPath"])
                    self.assertIn("%path", payload["recordPath"])
                    self.assertTrue(manager.recording["active"])
                    recording_dir = manager.session_dir / "recording"
                    self.assertTrue(recording_dir.is_dir())
                    (recording_dir / "clip.mp4").write_bytes(b"1234567890")
                    status = manager.status()
                    self.assertTrue(status["recording"]["active"])
                    self.assertEqual(status["recording"]["bytes"], 10)
                    self.assertEqual(status["recording"]["files"][0]["name"], "clip.mp4")
                    ok, message = manager.start_upload(sid)
                    self.assertFalse(ok)
                    self.assertIn("停止录像", message)
                    ok, message = manager.stop_recording(sid)
                    self.assertTrue(ok, message)
                    self.assertFalse(manager.recording["active"])
                    self.assertEqual(calls[-2][0:2], ("PATCH", "/v3/config/paths/patch/" + manager.media_path))
                    self.assertEqual(calls[-2][2], {"record": False})
                    self.assertEqual(calls[-1][0:2], ("DELETE", "/v3/config/paths/delete/" + manager.media_path))
                    status = manager.status()
                    self.assertFalse(status["recording"]["active"])
                    self.assertEqual(status["recording"]["bytes"], 10)
                    self.assertFalse(manager.stop_recording(sid)[0])
                manager.stop(sid)
                self.assertTrue(manager.status()["recording"]["files"])
            finally:
                manager.close()
                feed.close()

    def test_session_end_stops_active_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            calls = []

            def fake_media(config, method, resource, payload=None, timeout=2.0):
                calls.append((method, resource, payload))
                return 200, {"status": "ok"}

            try:
                with patch.object(sessions, "media_request", side_effect=fake_media):
                    ok, sid = manager.start(15)
                    self.assertTrue(ok)
                    self.assertTrue(manager.start_recording(sid)[0])
                    self.assertTrue(manager.stop(sid)[0])
                    self.assertTrue(wait_until(lambda: manager.state == "idle"))
                    self.assertFalse(manager.recording["active"])
                    self.assertTrue(any(method == "DELETE" and "/config/paths/delete/" in resource
                                        for method, resource, _ in calls))
            finally:
                feed.close()

    def test_upload_multipart_to_cloud_endpoint(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                received.append({"path": self.path, "headers": self.headers, "body": body})
                payload = json.dumps({"ok": True, "job": {"id": "cloud-job-1"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                feed = EventFeed(poll=0.02)
                config = make_config(tmp)
                config["cloud"] = {"url": f"http://127.0.0.1:{server.server_address[1]}",
                                   "token": "secret-token", "stride": 3,
                                   "render_overlay": True, "timeout": 30}
                manager = SessionManager(config, feed, runner=lambda m: FakeProc())
                try:
                    ok, sid = manager.start(15)
                    self.assertTrue(ok)
                    recording_dir = manager.session_dir / "recording"
                    recording_dir.mkdir()
                    video_bytes = b"fake-mp4-video-bytes" * 100
                    (recording_dir / "clip.mp4").write_bytes(video_bytes)
                    results = manager.session_dir / "results"
                    results.mkdir(exist_ok=True)
                    (results / "analysis.jsonl").write_text('{"t":"meta"}\n', encoding="utf-8")
                    (results / "online.jsonl").write_text('{"frame_id":1}\n', encoding="utf-8")
                    ok, message = manager.start_upload(sid)
                    self.assertTrue(ok, message)
                    self.assertTrue(wait_until(
                        lambda: manager.upload["status"] in ("done", "error"), timeout=5))
                    self.assertEqual(manager.upload["status"], "done", manager.upload)
                    self.assertEqual(manager.upload["job_id"], "cloud-job-1")
                    self.assertEqual(manager.upload["percent"], 100)
                    self.assertFalse(manager.start_upload("other-session")[0])
                    self.assertEqual(len(received), 1)
                    request = received[0]
                    self.assertEqual(request["path"], "/api/jobs")
                    self.assertEqual(request["headers"].get("X-API-Key"), "secret-token")
                    self.assertTrue(request["headers"].get("Content-Type", "").startswith(
                        "multipart/form-data; boundary="))
                    body = request["body"]
                    self.assertIn(b'name="video"; filename="clip.mp4"', body)
                    self.assertIn(video_bytes, body)
                    self.assertIn(b'name="analysis"; filename="analysis.jsonl"', body)
                    self.assertIn(b'name="online"; filename="online.jsonl"', body)
                    self.assertIn(b'name="stride"\r\n\r\n3', body)
                    self.assertIn(b'name="render_overlay"\r\n\r\n1', body)
                finally:
                    manager.close()
                    feed.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_upload_requires_configuration_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed = EventFeed(poll=0.02)
            manager = SessionManager(make_config(tmp), feed, runner=lambda m: FakeProc())
            try:
                ok, sid = manager.start(15)
                self.assertTrue(ok)
                ok, message = manager.start_upload(sid)
                self.assertFalse(ok)
                self.assertIn("没有录像", message)
                recording_dir = manager.session_dir / "recording"
                recording_dir.mkdir()
                (recording_dir / "clip.mp4").write_bytes(b"x")
                ok, message = manager.start_upload(sid)
                self.assertFalse(ok)
                self.assertIn("未配置", message)
            finally:
                manager.close()
                feed.close()


class RecordingHttpTests(unittest.TestCase):
    def test_admin_recording_status_and_buttons(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = Service(make_config(tmp), runner=lambda m: FakeProc())
            server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            opener = build_opener(ProxyHandler({}), HTTPCookieProcessor())
            urlopen = opener.open

            def post(path, **data):
                with urlopen(Request(base + "/api/" + path, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"}), timeout=5) as res:
                    return json.load(res)

            try:
                html = (ROOT / "eagle_eye/service/static/admin.html").read_text(encoding="utf-8")
                script = (ROOT / "eagle_eye/service/static/admin.js").read_text(encoding="utf-8")
                self.assertIn('id="record"', html)
                self.assertIn('id="upload"', html)
                self.assertIn("recording/start", script)
                self.assertIn("action('upload'", script)
                password = "test-only-password"
                set_password(service.auth.path, password)
                self.assertTrue(post("login", password=password)["ok"])
                with urlopen(base + "/api/status", timeout=5) as res:
                    status = json.loads(res.read())
                self.assertIn("recording", status)
                self.assertIn("upload", status)
                self.assertEqual(status["cloud"]["configured"], False)
                self.assertTrue(post("session/start", minutes=15)["ok"])
                sid = service.manager.session_id
                with patch.object(sessions, "media_request", return_value=(200, {"status": "ok"})):
                    self.assertTrue(post("recording/start", session_id=sid)["ok"])
                    self.assertTrue(service.manager.recording["active"])
                    self.assertTrue(post("recording/stop", session_id=sid)["ok"])
                    self.assertFalse(service.manager.recording["active"])
                with self.assertRaises(HTTPError) as caught:
                    post("recording/start", session_id="wrong")
                self.assertEqual(caught.exception.code, 409)
                with self.assertRaises(HTTPError) as caught:
                    post("upload")
                self.assertEqual(caught.exception.code, 400)
            finally:
                service.manager.stop()
                service.feed.close()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
