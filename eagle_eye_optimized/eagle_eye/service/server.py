"""LAN venue service. Public clients never contact MediaMTX control ports directly."""
import argparse
from collections import deque
import getpass
import hashlib
from http.client import HTTPConnection, HTTPException
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit

from sessions import EventFeed, SessionManager

HERE = Path(__file__).resolve().parent
DEFAULTS = dict(host="0.0.0.0", port=8080, session_root="~/.local/share/eagle-eye/sessions",
                default_minutes=30, max_minutes=180, video_delay_ms=700, webrtc_port=8889,
                hls_port=8888, media_api_port=9997, stream_path="eagle", deadline_poll=0.25,
                startup_timeout=75, stall_timeout=15, stream=dict(size="540p", bitrate=1500000),
                analysis=dict(enabled=True, pose_every=15, topdown_every=4),
                cloud=dict(url="", token="", stride=2, render_overlay=False, timeout=600),
                worker_env={})


def load_config(path=None):
    config = json.loads(json.dumps(DEFAULTS))
    if path:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(loaded.get("analysis"), dict):
            loaded["analysis"] = {**config["analysis"], **loaded["analysis"]}
        if isinstance(loaded.get("cloud"), dict):
            loaded["cloud"] = {**config["cloud"], **loaded["cloud"]}
        config.update(loaded)
    config["session_root"] = str(Path(config["session_root"]).expanduser().resolve())
    analysis = config.get("analysis")
    if not isinstance(analysis, dict) or type(analysis.get("enabled", True)) is not bool:
        raise ValueError("Invalid analysis config")
    for key, limit in (("pose_every", 300), ("topdown_every", 60)):
        value = analysis.get(key, DEFAULTS["analysis"][key])
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid analysis config")
    cloud = config.get("cloud")
    if not isinstance(cloud, dict):
        raise ValueError("Invalid cloud config")
    cloud = {**DEFAULTS["cloud"], **cloud}
    if not isinstance(cloud.get("url"), str) or not isinstance(cloud.get("token"), str):
        raise ValueError("Invalid cloud config")
    if cloud["url"] and urlsplit(cloud["url"]).scheme not in ("http", "https"):
        raise ValueError("Invalid cloud config")
    if type(cloud.get("stride")) is not int or not 1 <= cloud["stride"] <= 300:
        raise ValueError("Invalid cloud config")
    if type(cloud.get("render_overlay")) is not bool:
        raise ValueError("Invalid cloud config")
    if not isinstance(cloud.get("timeout"), (int, float)) or isinstance(cloud.get("timeout"), bool) \
            or not 1 <= cloud["timeout"] <= 3600:
        raise ValueError("Invalid cloud config")
    config["cloud"] = cloud
    if not 100 <= config["video_delay_ms"] <= 1500 or not re.fullmatch("[a-zA-Z0-9_-]+", config["stream_path"]):
        raise ValueError("Invalid overlay buffer or stream path")
    if config.get("cpu_khz", 0) not in (0, 1497600, 1651200, 1804800):
        raise ValueError("Invalid CPU preset")
    depth = config.get("read_depth", 8)
    if type(depth) is not int or not 1 <= depth <= 16:
        raise ValueError("Invalid read_depth")
    if config.get("worker_cpus") and not re.fullmatch(r"[0-7](?:[,-][0-7])*", config["worker_cpus"]):
        raise ValueError("Invalid Jetson CPU list")
    return config


def digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600000).hex()


def switch_to_hotspot():
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5)
        try:
            sock.connect("/run/eagle-eye-net/control.sock")
            sock.sendall(b'{"action":"hotspot"}\n')
            data = b""
            while b"\n" not in data and len(data) < 4096:
                chunk = sock.recv(1024)
                if not chunk:
                    break
                data += chunk
            payload = json.loads(data.decode("utf-8").strip() or "{}")
            return bool(payload.get("ok")), payload.get("message") or "操作失败"
        finally:
            sock.close()
    except (OSError, ValueError, UnicodeDecodeError):
        return False, "配网服务未就绪"


def set_password(path, password):
    if len(password) < 12 or len(password) > 128:
        raise ValueError("密码长度应为 12–128 位")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    salt = secrets.token_hex(16)
    temp = path.with_suffix("." + secrets.token_hex(6))
    with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(dict(salt=salt, key=digest(password, salt)), f)
    temp.replace(path)


class Auth:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.tokens = {}
        self.attempts = deque()

    def login(self, address, password):
        with self.lock:
            now = time.monotonic()
            while self.attempts and self.attempts[0][0] < now - 60:
                self.attempts.popleft()
            if len(self.attempts) >= 40 or sum(a == address for _, a in self.attempts) >= 6:
                return 429, ""
            self.attempts.append((now, address))
            saved = json.loads(self.path.read_text())
            if not isinstance(password, str) or len(password) > 128 or not secrets.compare_digest(
                    digest(password, saved["salt"]), saved["key"]):
                return 401, ""
            self.attempts.pop()
            self.tokens = {k: t for k, t in self.tokens.items() if t > now}
            token = secrets.token_urlsafe(32)
            self.tokens[token] = now + 8 * 3600
            return 200, token

    def valid(self, token):
        with self.lock:
            return self.tokens.get(token, 0) > time.monotonic()


class Service:
    def __init__(self, config, runner=None):
        self.config = config
        self.auth = Auth(Path(config["session_root"]).parent / "admin.json")
        self.feed = EventFeed()
        self.manager = SessionManager(config, self.feed, runner=runner)

    def handler(self):
        service, manager, config = self, self.manager, self.config
        files = {"/admin": "admin.html", "/": "view.html", "/view": "view.html",
                 "/app.css": "app.css", "/admin.js": "admin.js", "/view.js": "view.js",
                 "/qr.js": "lib/qrcode.js", "/hls.js": "lib/hls.light.min.js"}

        class Handler(BaseHTTPRequestHandler):
            timeout = 12

            def log_message(self, *args):
                pass  # no bearer URLs in access logs

            def end_headers(self):
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; "
                                 "worker-src 'self' blob:; img-src 'self' data: blob:; base-uri 'none'; frame-ancestors 'none'")
                super().end_headers()

            def send(self, status, data, mime="application/json", cookie=None):
                if not isinstance(data, bytes):
                    data = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", mime)
                if cookie:
                    self.send_header("Set-Cookie", cookie)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def fail(self, status, message):
                self.send(status, dict(ok=False, message=message))

            def static(self, name):
                mime = {"js": "application/javascript", "css": "text/css", "html": "text/html"}
                self.send(200, (HERE / "static" / name).read_bytes(), mime[name.split(".")[-1]] + "; charset=utf-8")

            def cookie(self):
                try:
                    jar = SimpleCookie(self.headers.get("Cookie", ""))
                    return jar["eagle_admin"].value if "eagle_admin" in jar else ""
                except CookieError:
                    return ""

            def do_GET(self):
                self.dispatch(False)

            def do_POST(self):
                self.dispatch(True)

            def dispatch(self, post):
                try:
                    self.route(post)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                except (ValueError, OverflowError):
                    self.fail(400, "请求格式错误")

            def route(self, post):
                url = urlsplit(self.path)
                path, query = url.path, parse_qs(url.query)
                if not post and path in files:
                    return self.static(files[path])
                body = b""
                if post:
                    origin = self.headers.get("Origin")
                    if origin and origin != "http://" + self.headers.get("Host", ""):
                        return self.fail(403, "不允许跨站操作")
                    size = int(self.headers.get("Content-Length", "0"))
                    if size < 0 or size > 65536 or "Transfer-Encoding" in self.headers:
                        return self.fail(413, "请求过大")
                    body = self.rfile.read(size)
                viewer = re.fullmatch(r"/v/([A-Za-z0-9_-]{32})/(.*)", path)
                if viewer:
                    token, resource = viewer.groups()
                    if not post and not resource:
                        return self.static("view.html")
                    with manager.lock:
                        if not manager.allowed(token):
                            return self.fail(410, "本场已结束或观看码已失效")
                        media_path = manager.media_path
                        if not post and resource == "status":
                            vid = query.get("viewer", [""])[0]
                            snapshot = manager.status(vid if re.fullmatch("[a-z0-9]{12,32}", vid) else "")
                    if not post and resource == "status":
                        return self.send(200, snapshot)
                    if not post and resource == "analysis":
                        if not manager.allowed(token):
                            return self.fail(410, "本场已结束或观看码已失效")
                        return self.send(200, manager.analysis_snapshot())
                    if not post and resource == "topdown.jpg":
                        if not manager.allowed(token):
                            return self.fail(410, "本场已结束或观看码已失效")
                        path = manager.analysis_topdown_path()
                        if path is None:
                            return self.fail(404, "暂无俯视图")
                        try:
                            return self.send(200, path.read_bytes(), "image/jpeg")
                        except OSError:
                            return self.fail(404, "暂无俯视图")
                    if not post and resource == "events":
                        return self.sse(lambda: manager.allowed(token))
                    if post and resource == "whep" and self.headers.get_content_type() == "application/sdp":
                        return self.proxy(media_path, "whep", body)
                    if not post and re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:m3u8|mp4|m4s|ts)", resource):
                        session = query.get("session", [""])[0]
                        if resource == "index.m3u8":
                            resource += "?cookieCheck=1"
                        elif re.fullmatch("[0-9a-f-]{36}", session):
                            resource += "?session=" + session
                        return self.proxy(media_path, resource)
                    return self.fail(404, "资源不存在")
                if post:
                    if self.headers.get_content_type() != "application/json":
                        return self.fail(415, "需要 JSON")
                    data = json.loads(body)
                    if not isinstance(data, dict):
                        return self.fail(400, "需要 JSON 对象")
                    if path == "/api/login":
                        status, token = service.auth.login(self.client_address[0], data.get("password"))
                        if status != 200:
                            return self.fail(status, "请稍后重试" if status == 429 else "密码错误")
                        return self.send(200, {"ok": True}, cookie="eagle_admin=" + token +
                                         "; Max-Age=28800; HttpOnly; SameSite=Strict; Path=/api")
                admin = self.cookie()
                if not service.auth.valid(admin):
                    return self.fail(401, "请登录管理台")
                if not post:
                    if path == "/api/status":
                        return self.send(200, manager.status())
                    if path == "/api/analysis":
                        return self.send(200, manager.analysis_snapshot())
                    if path == "/api/events":
                        return self.send(200, {"events": service.feed.since(int(query.get("since", ["0"])[0]))})
                    if path == "/api/events/sse":
                        return self.sse(lambda: service.auth.valid(admin))
                elif path == "/api/logout":
                    with service.auth.lock:
                        service.auth.tokens.pop(admin, None)
                    return self.send(200, {"ok": True}, cookie="eagle_admin=; Max-Age=0; Path=/api; HttpOnly; SameSite=Strict")
                elif path.startswith("/api/session/"):
                    sid = data.get("session_id")
                    if path == "/api/session/start":
                        ok, msg = manager.start(data.get("minutes", config["default_minutes"]))
                    elif path == "/api/session/extend":
                        ok, msg = manager.extend(data.get("minutes"), sid)
                    elif path == "/api/session/stop" and isinstance(sid, str):
                        ok, msg = manager.stop(sid)
                    else:
                        return self.fail(400, "请提供场次编号")
                    return self.send(200 if ok else 409, {"ok": ok, "message": msg})
                elif path == "/api/network/hotspot":
                    with manager.lock:
                        active = manager.state in ("starting", "running")
                    if active:
                        return self.fail(409, "请先结束本场")
                    ok, msg = switch_to_hotspot()
                    return self.send(200 if ok else 503, {"ok": ok, "message": msg})
                elif path in ("/api/recording/start", "/api/recording/stop", "/api/upload"):
                    sid = data.get("session_id")
                    if not isinstance(sid, str) or not sid:
                        return self.fail(400, "请提供场次编号")
                    if path == "/api/recording/start":
                        ok, msg = manager.start_recording(sid)
                    elif path == "/api/recording/stop":
                        ok, msg = manager.stop_recording(sid)
                    else:
                        ok, msg = manager.start_upload(sid,data.get("filename"))
                    return self.send(200 if ok else 409, {"ok": ok, "message": msg})
                self.fail(404, "资源不存在")

            def sse(self, allowed):
                feed = service.feed
                with feed.condition:
                    seq = int(self.headers.get("Last-Event-ID") or feed.next_seq - 1)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                while allowed() and not feed.stopping.is_set():
                    events = feed.wait(seq)
                    if not allowed():
                        break
                    if not events:
                        self.wfile.write(b": ping\n\n")
                    for event in events:
                        seq = event["seq"]
                        self.wfile.write(("id: %d\ndata: %s\n\n" % (seq, json.dumps(event))).encode())
                    self.wfile.flush()

            def proxy(self, media_path, name, body=None):
                port = config["webrtc_port" if body is not None else "hls_port"]
                conn = HTTPConnection("127.0.0.1", port, timeout=9)
                try:
                    conn.request(self.command, "/" + media_path + "/" + name, body,
                                 {"Content-Type": "application/sdp"} if body is not None else {})
                    response = conn.getresponse()
                    payload = response.read(8 * 1024 * 1024)
                    self.send(response.status, payload, response.getheader("Content-Type", "application/octet-stream"))
                except (OSError, HTTPException):
                    self.fail(503, "视频服务未就绪")
                finally:
                    conn.close()

        return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--port", type=int)
    parser.add_argument("--set-password", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    path = Path(config["session_root"]).parent / "admin.json"
    if args.set_password:
        set_password(path, getpass.getpass("管理员新密码 (12–128 位) "))
        return
    if not path.is_file():
        parser.error("请先运行 server.py --set-password")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        parser.error("请使用普通板端账户启动服务")
    service = Service(config)
    with ThreadingHTTPServer((config["host"], args.port or config["port"]), service.handler()) as server:
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            service.manager.close()
            service.feed.close()


if __name__ == "__main__":
    main()
