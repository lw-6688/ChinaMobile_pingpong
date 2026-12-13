"""Local service layer: sessions, event feed and viewer pages. Stdlib only."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8080,
    "session_root": "/var/lib/eagle-eye/sessions",
    "default_minutes": 30,
    "max_minutes": 180,
    "video_delay_ms": 700,
    "webrtc_port": 8889,
    "hls_port": 8888,
    "stream_path": "eagle",
    "privileged": True,
    "irq_cpu": 2,
    "grace_seconds": 30,
    "deadline_poll": 2.0,
    "stream": {"size": "540p", "bitrate": 1500000},
    "worker_env": {},
}


def load_config(path=None):
    config = dict(DEFAULTS)
    config["stream"] = dict(DEFAULTS["stream"])
    config["worker_env"] = dict(DEFAULTS["worker_env"])
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        config.update(data)
    return config


class EventFeed:
    """Incrementally parse a session's online.jsonl and fan out new events."""

    def __init__(self, poll=0.15):
        self.condition = threading.Condition()
        self.path = None
        self.position = 0
        self.buffer = b""
        self.events = []
        self.next_seq = 1
        self.poll = poll
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="event-feed", daemon=True)
        self.thread.start()

    def set_path(self, path):
        with self.condition:
            self.path = Path(path) if path is not None else None
            self.position = 0
            self.buffer = b""
            self.events = []
            self.condition.notify_all()

    def _parse(self):
        if self.path is None:
            return
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        if size < self.position:
            self.position = 0
            self.buffer = b""
        if size == self.position:
            return
        with self.path.open("rb") as handle:
            handle.seek(self.position)
            chunk = handle.read()
        data = self.buffer + chunk
        lines = data.split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            self.position += len(line) + 1
            event["seq"] = self.next_seq
            self.next_seq += 1
            event["ts"] = time.time()
            self.events.append(event)

    def _run(self):
        while not self.stopping.is_set():
            with self.condition:
                self._parse()
                if self.events:
                    self.condition.notify_all()
            self.stopping.wait(self.poll)

    def since(self, seq):
        with self.condition:
            return [event for event in self.events if event["seq"] > seq]

    def wait(self, seq, timeout=10.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            while not self.stopping.is_set():
                fresh = [event for event in self.events if event["seq"] > seq]
                if fresh:
                    return fresh
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self.condition.wait(remaining)
        return []

    def close(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()


class SessionManager:
    """Owns the worker process and the privileged tuning around it."""

    def __init__(self, config, feed, runner=None):
        self.config = config
        self.feed = feed
        self.runner = runner or self._spawn
        self.lock = threading.Lock()
        self.state = "idle"
        self.session_id = None
        self.session_dir = None
        self.started_at = None
        self.ends_at = None
        self.minutes = None
        self.proc = None
        self.monitor = None
        self.deadline = None
        self.saved_mode = None
        self.irq_path = None
        self.irq_before = None
        self.clocks = None

    def _privileged(self):
        return (self.config.get("privileged") and os.name == "posix"
                and hasattr(os, "geteuid") and os.geteuid() == 0)

    def _run(self, command):
        return subprocess.run(command, capture_output=True, text=True, timeout=30)

    def prepare_system(self):
        if not self._privileged():
            return
        try:
            mode = self._run(["nvpmodel", "-q"]).stdout.strip().splitlines()
            self.saved_mode = int(mode[-1].strip()) if mode else None
            self.clocks = str(Path(self.session_dir) / "clocks")
            self._run(["jetson_clocks", "--store", self.clocks])
            self._run(["jetson_clocks"])
            self._run(["nvpmodel", "-m", "0"])

            irq = None
            for line in Path("/proc/interrupts").read_text().splitlines():
                if line.rstrip().endswith("xhci-hcd:usb1"):
                    irq = line.split(":")[0].strip()
                    break
            if irq:
                self.irq_path = Path("/proc/irq") / irq / "smp_affinity_list"
                self.irq_before = self.irq_path.read_text().strip()
                self.irq_path.write_text(str(self.config["irq_cpu"]))
        except Exception as exc:  # keep the session usable even if tuning fails
            print(f"prepare_system: {exc}", flush=True)

    def restore_system(self):
        if not self._privileged():
            return
        if self.irq_path is not None and self.irq_before is not None:
            try:
                self.irq_path.write_text(self.irq_before)
            except Exception as exc:
                print(f"restore irq: {exc}", flush=True)
        self.irq_path = None
        self.irq_before = None
        if self.clocks and Path(self.clocks).exists():
            try:
                self._run(["jetson_clocks", "--restore", self.clocks])
            except Exception as exc:
                print(f"restore clocks: {exc}", flush=True)
        if self.saved_mode is not None:
            try:
                self._run(["nvpmodel", "-m", str(self.saved_mode)])
            except Exception as exc:
                print(f"restore mode: {exc}", flush=True)
        self.saved_mode = None
        self.clocks = None

    def _worker_command(self, minutes):
        script = Path(__file__).resolve().parent / "session.sh"
        frames = int(minutes) * 60 * 30
        env = dict(os.environ)
        env.update(self.config.get("worker_env") or {})
        env["SESSION_DIR"] = str(self.session_dir)
        env["SESSION_MINUTES"] = str(minutes)
        env["SESSION_FRAMES"] = str(frames)
        for key in ("size", "bitrate"):
            if key in self.config["stream"]:
                env[f"STREAM_{key.upper()}"] = str(self.config["stream"][key])
        return ["bash", str(script)], env

    def _spawn(self, minutes):
        command, env = self._worker_command(minutes)
        log = Path(self.session_dir) / "worker.log"
        return subprocess.Popen(command, env=env, stdout=log.open("ab"),
                                stderr=subprocess.STDOUT, start_new_session=True)

    def _finish(self):
        with self.lock:
            self.proc = None
        self.restore_system()
        with self.lock:
            self.state = "idle"
            self.ends_at = None

    def _watch(self, proc):
        proc.wait()
        self._finish()

    def _watch_deadline(self, session_id):
        grace = float(self.config.get("grace_seconds", 30))
        poll = float(self.config.get("deadline_poll", 2.0))
        while True:
            with self.lock:
                if self.state != "running" or self.session_id != session_id:
                    return
                expired = self.ends_at is not None and time.time() > self.ends_at + grace
            if expired:
                self.stop()
                return
            time.sleep(poll)

    def start(self, minutes):
        try:
            minutes = int(minutes)
        except (TypeError, ValueError):
            return False, "minutes must be an integer"
        if not 1 <= minutes <= self.config["max_minutes"]:
            return False, f"minutes must be 1..{self.config['max_minutes']}"
        with self.lock:
            if self.state != "idle":
                return False, f"session is {self.state}"
            self.state = "starting"
            self.minutes = minutes
            self.session_id = time.strftime("%Y%m%d-%H%M%S")
            self.session_dir = Path(self.config["session_root"]) / self.session_id
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.started_at = time.time()
            self.ends_at = self.started_at + minutes * 60
        self.prepare_system()
        self.feed.set_path(self.session_dir / "results" / "online.jsonl")
        try:
            proc = self.runner(minutes)
        except Exception as exc:
            self._finish()
            return False, f"cannot start worker: {exc}"
        with self.lock:
            self.proc = proc
            self.state = "running"
            self.monitor = threading.Thread(target=self._watch, args=(proc,),
                                            name="session-monitor", daemon=True)
            self.monitor.start()
            self.deadline = threading.Thread(target=self._watch_deadline, args=(self.session_id,),
                                             name="session-deadline", daemon=True)
            self.deadline.start()
        return True, self.session_id

    def stop(self):
        with self.lock:
            if self.state != "running" or self.proc is None:
                return False, "no running session"
            self.state = "stopping"
            proc = self.proc
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        self._finish()
        return True, "stopped"

    def status(self):
        with self.lock:
            remaining = max(0, int(self.ends_at - time.time())) if self.ends_at else 0
            return {
                "state": self.state,
                "session_id": self.session_id,
                "minutes": self.minutes,
                "remaining_s": remaining,
                "events": len(self.feed.events),
                "video_delay_ms": self.config["video_delay_ms"],
                "webrtc_port": self.config["webrtc_port"],
                "hls_port": self.config["hls_port"],
                "stream_path": self.config["stream_path"],
            }


class Service:
    def __init__(self, config, runner=None):
        self.config = config
        self.feed = EventFeed()
        self.manager = SessionManager(config, self.feed, runner=runner)
        self.static = Path(__file__).resolve().parent / "static"

    def handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _json(self, payload, status=200):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _page(self, name):
                path = service.static / name
                if not path.exists():
                    self._json({"error": "not found"}, 404)
                    return
                body = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self):
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length) or b"{}")

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/view"):
                    self._page("view.html")
                elif path == "/admin":
                    self._page("admin.html")
                elif path == "/api/status":
                    self._json(service.manager.status())
                elif path == "/api/events":
                    query = self.path.split("?", 1)[1] if "?" in self.path else ""
                    seq = 0
                    for part in query.split("&"):
                        if part.startswith("since="):
                            try:
                                seq = int(part.split("=", 1)[1])
                            except ValueError:
                                pass
                    self._json({"events": service.feed.since(seq)})
                elif path == "/api/events/sse":
                    self._sse()
                else:
                    self._json({"error": "not found"}, 404)

            def _sse(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    seq = int(self.headers.get("Last-Event-ID") or 0)
                except ValueError:
                    seq = 0
                try:
                    while True:
                        events = service.feed.wait(seq, timeout=10)
                        if not events:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                            continue
                        for event in events:
                            self.wfile.write(f"id: {event['seq']}\ndata: {json.dumps(event)}\n\n"
                                             .encode("utf-8"))
                            seq = event["seq"]
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                try:
                    payload = self._body()
                except ValueError:
                    self._json({"error": "invalid json"}, 400)
                    return
                if path == "/api/session/start":
                    ok, message = service.manager.start(payload.get("minutes",
                                                                    service.config["default_minutes"]))
                    self._json({"ok": ok, "message": message}, 200 if ok else 409)
                elif path == "/api/session/stop":
                    ok, message = service.manager.stop()
                    self._json({"ok": ok, "message": message}, 200 if ok else 409)
                else:
                    self._json({"error": "not found"}, 404)

        return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parent / "config.json")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = load_config(args.config if args.config.exists() else None)
    if args.port:
        config["port"] = args.port
    service = Service(config)
    server = ThreadingHTTPServer((config["host"], config["port"]), service.handler())
    print(f"eagle-eye service on http://{config['host']}:{config['port']}", flush=True)

    def shutdown(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, shutdown)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.manager.stop()
        service.feed.close()
        server.server_close()


if __name__ == "__main__":
    main()
