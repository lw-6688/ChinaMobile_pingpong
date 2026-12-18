#!/usr/bin/env python3
import hashlib
import json
import os
import pwd
import re
import signal
import socket
import socketserver
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
STATE_DIR = Path("/run/eagle-eye-net")
STATE_FILE = STATE_DIR / "state.json"
SCAN_FILE = STATE_DIR / "scan.json"
SOCKET_PATH = STATE_DIR / "control.sock"
HOTSPOT_NAME = "OrinHotspot"
PORTAL_IP = "10.42.0.1"
PORTAL_PORT = 80
CERT_FILE = HERE / "portal.crt"
KEY_FILE = HERE / "portal.key"
EAGLE_USER = "nvidia"
try:
    EAGLE_UID = pwd.getpwnam(EAGLE_USER).pw_uid
    EAGLE_GID = pwd.getpwnam(EAGLE_USER).pw_gid
except KeyError:
    EAGLE_UID = 1000
    EAGLE_GID = 1000

STATE_LOCK = threading.Lock()
OP_LOCK = threading.Lock()
STATE = {"mode": "starting", "ssid": None, "ip": PORTAL_IP, "error": None, "updated": time.time()}
SCAN = []
HOTSPOT_UUID = ""
HOTSPOT_SSID = ""


def run(args, timeout=20):
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=timeout)
        return result.returncode, result.stdout or "", result.stderr or ""
    except subprocess.TimeoutExpired as error:
        out = error.stdout or ""
        err = error.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return 124, out, err or "timeout"
    except OSError as error:
        return 127, "", str(error)


def terse_split(line):
    parts = []
    current = []
    escaped = False
    for char in line:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == ":":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def wlan_ip():
    code, out, _ = run(["ip", "-4", "-o", "addr", "show", "dev", "wlan0"], timeout=5)
    match = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", out) if code == 0 else None
    return match.group(1) if match else ""


def device_wifi():
    _, state_out, _ = run(["nmcli", "-g", "GENERAL.STATE", "device", "show", "wlan0"], timeout=5)
    match = re.search(r"(\d+)", state_out)
    state = int(match.group(1)) if match else 0
    _, conn_out, _ = run(["nmcli", "-g", "GENERAL.CONNECTION", "device", "show", "wlan0"], timeout=5)
    return state, conn_out.strip()


def active_wlan_uuid():
    code, out, _ = run(["nmcli", "-t", "-f", "UUID,DEVICE", "con", "show", "--active"], timeout=5)
    if code != 0:
        return ""
    for line in out.splitlines():
        parts = terse_split(line)
        if len(parts) >= 2 and parts[1].strip() == "wlan0":
            return parts[0].strip()
    return ""


def wifi_profiles():
    code, out, _ = run(["nmcli", "-t", "--escape", "yes", "-f", "NAME,UUID,TYPE", "con", "show"], timeout=8)
    profiles = []
    if code != 0:
        return profiles
    for line in out.splitlines():
        parts = terse_split(line)
        if len(parts) < 3:
            continue
        name, uuid, kind = parts[0], parts[1], parts[2]
        if kind not in ("802-11-wireless", "wifi"):
            continue
        _, ssid_out, _ = run(["nmcli", "--escape", "no", "-g", "802-11-wireless.ssid",
                              "con", "show", "uuid", uuid], timeout=5)
        profiles.append({"name": name, "uuid": uuid, "ssid": ssid_out.rstrip("\n")})
    return profiles


def hotspot_profile():
    for profile in wifi_profiles():
        if profile["name"] == HOTSPOT_NAME and profile["uuid"]:
            return profile
    return None


def hotspot_active():
    state, _ = device_wifi()
    return state == 100 and active_wlan_uuid() == HOTSPOT_UUID and wlan_ip() == PORTAL_IP


def save_state(**changes):
    with STATE_LOCK:
        STATE.update(changes)
        STATE["updated"] = time.time()
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(STATE, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o644)
        tmp.replace(STATE_FILE)


def state_snapshot():
    with STATE_LOCK:
        return dict(STATE)


def save_scan(networks):
    global SCAN
    SCAN = list(networks)
    tmp = SCAN_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(SCAN, ensure_ascii=False), encoding="utf-8")
    os.chmod(tmp, 0o644)
    tmp.replace(SCAN_FILE)


def load_scan():
    global SCAN
    try:
        data = json.loads(SCAN_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            SCAN = [item for item in data if isinstance(item, dict) and item.get("ssid")]
    except (OSError, ValueError):
        SCAN = []


def scan_wifi():
    code, out, _ = run(["nmcli", "-t", "--escape", "yes", "-f", "SSID,SIGNAL,SECURITY",
                        "dev", "wifi", "list", "--rescan", "yes"], timeout=20)
    if code != 0:
        return []
    found = {}
    for line in out.splitlines():
        parts = terse_split(line)
        if len(parts) < 3:
            continue
        ssid, signal_text, security = parts[0], parts[1], ":".join(parts[2:])
        if not ssid or ssid == HOTSPOT_SSID:
            continue
        try:
            signal = int(signal_text)
        except ValueError:
            continue
        if security == "--":
            security = ""
        previous = found.get(ssid)
        if previous is None or signal > previous["signal"]:
            found[ssid] = {"ssid": ssid, "signal": signal, "security": security}
    return sorted(found.values(), key=lambda item: -item["signal"])


def set_all_autoconnect_off():
    code, out, _ = run(["nmcli", "-t", "-f", "UUID,TYPE", "con", "show"], timeout=8)
    if code != 0:
        return
    for line in out.splitlines():
        parts = terse_split(line)
        if len(parts) < 2 or parts[1] not in ("802-11-wireless", "wifi"):
            continue
        rc, _, err = run(["nmcli", "con", "modify", "uuid", parts[0], "connection.autoconnect", "no"], timeout=10)
        if rc != 0:
            print("autoconnect-off failed", rc, err.strip(), flush=True)


def activate_hotspot():
    if hotspot_active():
        return True, None
    code, out, err = run(["nmcli", "--wait", "30", "con", "up", "uuid", HOTSPOT_UUID], timeout=40)
    deadline = time.time() + 15
    while time.time() < deadline:
        if hotspot_active():
            return True, None
        time.sleep(0.4)
    print("hotspot activation failed", code, err.strip(), flush=True)
    return False, "无法启动设备热点"


def restart_eagle():
    runtime = "/run/user/%d" % EAGLE_UID
    cmd = ["runuser", "-u", EAGLE_USER, "--", "env",
           "XDG_RUNTIME_DIR=" + runtime,
           "DBUS_SESSION_BUS_ADDRESS=unix:path=" + runtime + "/bus",
           "systemctl", "--user", "restart", "eagle-media.service", "eagle-eye.service"]
    for attempt in range(3):
        code, out, err = run(cmd, timeout=35)
        if code == 0:
            return True
        print("restart eagle failed", attempt + 1, code, err.strip(), flush=True)
        time.sleep(1.5)
    return False


def friendly_error(text, code):
    lowered = (text or "").lower()
    if "no network with ssid" in lowered or "未找到" in (text or "") or "no network" in lowered:
        return "未找到该 Wi-Fi，请检查名称或信号"
    if ("secrets were required" in lowered or "no secrets" in lowered or "password" in lowered
            or "密码" in (text or "") or "802-1x" in lowered or "supplicant" in lowered):
        return "Wi-Fi 密码错误，请重新输入"
    if code == 124 or "timeout" in lowered or "超时" in (text or ""):
        return "连接超时，请检查 Wi-Fi 信号和密码"
    return "无法连接该 Wi-Fi，请检查密码、信号或路由器设置"


def configure_profile(ssid, password, open_net):
    profiles = wifi_profiles()
    matches = [p for p in profiles if p["ssid"] == ssid and p["uuid"] != HOTSPOT_UUID
               and (open_net == (p["name"].endswith("-open")))]
    if open_net:
        matches = [p for p in profiles if p["name"] == "eagle-wifi-" +
                   hashlib.sha256(ssid.encode("utf-8")).hexdigest()[:12] + "-open"]
        if matches:
            uuid = matches[0]["uuid"]
            code, _, err = run(["nmcli", "con", "modify", "uuid", uuid, "connection.autoconnect", "no",
                                "ipv4.method", "auto", "ipv6.method", "auto"], timeout=15)
            if code != 0:
                raise ValueError("保存 Wi-Fi 配置失败")
            return uuid
        con_name = "eagle-wifi-" + hashlib.sha256(ssid.encode("utf-8")).hexdigest()[:12] + "-open"
        args = ["nmcli", "con", "add", "type", "wifi", "ifname", "wlan0", "con-name", con_name,
                "ssid", ssid, "connection.autoconnect", "no", "ipv4.method", "auto", "ipv6.method", "auto"]
        code, _, err = run(args, timeout=15)
        if code != 0:
            raise ValueError("保存 Wi-Fi 配置失败")
        code, out, _ = run(["nmcli", "-g", "connection.uuid", "con", "show", "id", con_name], timeout=5)
        uuid = out.strip().splitlines()[0].strip() if out.strip() else ""
        if code != 0 or not uuid:
            raise ValueError("未获取到新 Wi-Fi 配置")
        return uuid
    if matches:
        uuid = matches[0]["uuid"]
        args = ["nmcli", "con", "modify", "uuid", uuid, "connection.autoconnect", "no",
                "ipv4.method", "auto", "ipv6.method", "auto"]
        if password:
            args += ["wifi-sec.key-mgmt", "wpa-psk", "wifi-sec.psk", password]
        code, _, err = run(args, timeout=15)
        if code != 0:
            raise ValueError("保存 Wi-Fi 配置失败")
        return uuid
    con_name = "eagle-wifi-" + hashlib.sha256(ssid.encode("utf-8")).hexdigest()[:12]
    args = ["nmcli", "con", "add", "type", "wifi", "ifname", "wlan0", "con-name", con_name,
            "ssid", ssid, "connection.autoconnect", "no", "ipv4.method", "auto", "ipv6.method", "auto"]
    if password:
        args += ["wifi-sec.key-mgmt", "wpa-psk", "wifi-sec.psk", password]
    code, _, err = run(args, timeout=15)
    if code != 0:
        raise ValueError("保存 Wi-Fi 配置失败")
    code, out, _ = run(["nmcli", "-g", "connection.uuid", "con", "show", "id", con_name], timeout=5)
    uuid = out.strip().splitlines()[0].strip() if out.strip() else ""
    if code != 0 or not uuid:
        raise ValueError("未获取到新 Wi-Fi 配置")
    return uuid


def activate_target(uuid):
    code, out, err = run(["nmcli", "--wait", "25", "con", "up", "uuid", uuid], timeout=35)
    wait_seconds = 12 if code == 0 else 5
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        ip = wlan_ip()
        if device_wifi()[0] == 100 and active_wlan_uuid() == uuid and ip and not ip.startswith("10.42.0."):
            return True, ip, ""
        time.sleep(0.5)
    return False, "", friendly_error((err + "\n" + out).strip(), code)


def do_connect(uuid, ssid):
    try:
        time.sleep(1.0)
        ok, ip, error = activate_target(uuid)
        if ok:
            save_state(mode="lan", ssid=ssid, ip=ip, error=None)
            restart_eagle()
            return
        run(["nmcli", "con", "down", "uuid", uuid], timeout=10)
        restored, _ = activate_hotspot()
        message = error or "无法连接该 Wi-Fi"
        if not restored:
            message += "；热点恢复失败，请重启设备"
        save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error=message)
        if restored:
            restart_eagle()
    except Exception as error:
        print("connect worker error", type(error).__name__, flush=True)
        try:
            restored, _ = activate_hotspot()
            message = "连接过程出现异常，请重试"
            if not restored:
                message += "；热点恢复失败，请重启设备"
            save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error=message)
        except Exception:
            save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error="连接失败，请重启设备")


def do_hotspot():
    try:
        time.sleep(1.2)
        ok, _ = activate_hotspot()
        if ok:
            save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error=None)
            restart_eagle()
        else:
            save_state(mode="lan", error="切换配网热点失败，请重启设备")
    except Exception:
        save_state(mode="lan", error="切换配网热点失败，请重启设备")


def trigger_hotspot():
    with OP_LOCK:
        mode = state_snapshot().get("mode")
        if mode == "hotspot":
            return 200, {"ok": True, "message": "已处于配网热点模式"}
        if mode == "switching":
            return 409, {"ok": False, "message": "正在切换网络，请稍候"}
        save_state(mode="switching", ssid=None, error=None)
    threading.Thread(target=do_hotspot, daemon=True).start()
    return 200, {"ok": True, "message": "正在切换到配网热点"}


def start_connect(data):
    global HOTSPOT_SSID
    ssid = data.get("ssid")
    password = data.get("password", "")
    saved = bool(data.get("saved", False))
    open_net = bool(data.get("open", False))
    if not isinstance(ssid, str):
        return 400, {"ok": False, "message": "请选择或填写 Wi-Fi 名称"}
    ssid = ssid.strip()
    if not ssid or len(ssid.encode("utf-8")) > 32 or "\n" in ssid or "\x00" in ssid:
        return 400, {"ok": False, "message": "Wi-Fi 名称格式不正确"}
    if ssid == HOTSPOT_SSID:
        return 400, {"ok": False, "message": "不能连接到设备自身热点"}
    if not isinstance(password, str):
        return 400, {"ok": False, "message": "密码格式不正确"}
    password = password.strip()
    if not saved:
        scanned = next((item for item in SCAN if item.get("ssid") == ssid), None)
        security = (scanned or {}).get("security", "")
        scanned_open = scanned is not None and security in ("", "--")
        if not open_net and not scanned_open and not password:
            return 400, {"ok": False, "message": "请输入 Wi-Fi 密码"}
        if password and not (8 <= len(password) <= 63 or
                             (len(password) == 64 and re.fullmatch(r"[0-9a-fA-F]{64}", password))):
            return 400, {"ok": False, "message": "密码长度应为 8–63 位，或 64 位十六进制"}
        if not password and scanned is not None and not scanned_open and not open_net:
            return 400, {"ok": False, "message": "请输入 Wi-Fi 密码"}
        if not password and scanned is None and not open_net:
            return 400, {"ok": False, "message": "请输入 Wi-Fi 密码（开放网络请勾选“开放网络”）"}
        if not password or scanned_open:
            open_net = True
    with OP_LOCK:
        if state_snapshot().get("mode") == "switching":
            return 409, {"ok": False, "message": "正在切换网络，请稍候"}
        if state_snapshot().get("mode") != "hotspot":
            return 409, {"ok": False, "message": "设备当前不在配网热点模式"}
        try:
            if saved:
                matches = [p for p in wifi_profiles()
                           if p["ssid"] == ssid and p["uuid"] != HOTSPOT_UUID]
                if not matches:
                    return 404, {"ok": False, "message": "未找到已保存网络，请重新输入密码"}
                uuid = matches[0]["uuid"]
                run(["nmcli", "con", "modify", "uuid", uuid, "connection.autoconnect", "no",
                     "ipv4.method", "auto", "ipv6.method", "auto"], timeout=15)
                open_net = False
            else:
                uuid = configure_profile(ssid, password, open_net)
        except ValueError as error:
            return 400, {"ok": False, "message": str(error)}
        save_state(mode="switching", ssid=ssid, error=None)
    threading.Thread(target=do_connect, args=(uuid, ssid), daemon=True).start()
    return 200, {"ok": True, "message": "正在连接 " + ssid}


class PortalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


class PortalTLSServer(PortalHTTPServer):
    def __init__(self, server_address, handler, context):
        self.context = context
        super().__init__(server_address, handler)

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(5)
        try:
            tls = self.context.wrap_socket(conn, server_side=True)
            tls.settimeout(None)
            return tls, address
        except (ssl.SSLError, OSError):
            try:
                conn.close()
            except OSError:
                pass
            raise OSError("tls handshake failed")


class PortalHandler(BaseHTTPRequestHandler):
    server_version = "EagleEyePortal/1.0"

    def log_message(self, *args):
        pass

    def send_bytes(self, status, body, ctype, headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status, data):
        self.send_bytes(status, json.dumps(data, ensure_ascii=False),
                        "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/hotspot-detect.html", "/generate_204", "/connecttest.txt",
                    "/ncsi.txt", "/library/test/success.html"):
            print("portal-probe", self.client_address[0], path, flush=True)
        if path in ("/hotspot-detect.html", "/library/test/success.html", "/generate_204"):
            return self.send_bytes(302, b"", "text/plain", {"Location": "http://10.42.0.1/"})
        if path in ("/", "/index.html", "/connecttest.txt", "/ncsi.txt"):
            try:
                page = (HERE / "portal.html").read_bytes()
            except OSError:
                return self.send_bytes(500, "portal page missing", "text/plain; charset=utf-8")
            return self.send_bytes(200, page, "text/html; charset=utf-8")
        if path == "/api/networks":
            snapshot = state_snapshot()
            saved = []
            seen = set()
            for profile in wifi_profiles():
                ssid = profile["ssid"]
                if not ssid or profile["uuid"] == HOTSPOT_UUID or ssid == HOTSPOT_SSID or ssid in seen:
                    continue
                seen.add(ssid)
                saved.append({"ssid": ssid})
            return self.send_json(200, {
                "ok": True,
                "state": snapshot,
                "networks": list(SCAN),
                "saved": saved,
                "hotspot_ssid": HOTSPOT_SSID,
                "portal_url": "http://10.42.0.1/",
                "admin_url": "http://10.42.0.1:8080/admin",
                "mdns_admin_url": "http://eagle-eye.local:8080/admin",
            })
        if path == "/api/status":
            return self.send_json(200, {"ok": True, "state": state_snapshot()})
        if path.startswith("/api/"):
            return self.send_json(404, {"ok": False, "message": "资源不存在"})
        return self.send_bytes(302, b"", "text/plain", {"Location": "http://10.42.0.1/"})

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != "/api/connect":
            return self.send_json(404, {"ok": False, "message": "资源不存在"})
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self.send_json(403, {"ok": False, "message": "不允许跨站操作"})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"ok": False, "message": "需要 JSON"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_json(400, {"ok": False, "message": "请求格式错误"})
        if length <= 0 or length > 8192 or "Transfer-Encoding" in self.headers:
            return self.send_json(413, {"ok": False, "message": "请求过大或为空"})
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self.send_json(400, {"ok": False, "message": "请求格式错误"})
        if not isinstance(data, dict):
            return self.send_json(400, {"ok": False, "message": "需要 JSON 对象"})
        status, payload = start_connect(data)
        return self.send_json(status, payload)


def handle_control(conn):
    try:
        with conn:
            conn.settimeout(5)
            data = b""
            while len(data) < 4096:
                chunk = conn.recv(1024)
                if not chunk:
                    break
                data += chunk
                if b"\n" in data:
                    break
            try:
                request = json.loads(data.decode("utf-8").strip() or "{}")
            except (ValueError, UnicodeDecodeError):
                request = {}
            action = request.get("action") if isinstance(request, dict) else None
            if action == "status":
                payload = {"ok": True, "state": state_snapshot()}
            elif action == "hotspot":
                _, payload = trigger_hotspot()
            else:
                payload = {"ok": False, "message": "未知操作"}
            conn.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError:
        pass


def control_server():
    try:
        SOCKET_PATH.unlink()
    except FileNotFoundError:
        pass
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(SOCKET_PATH))
    os.chmod(SOCKET_PATH, 0o660)
    os.chown(SOCKET_PATH, 0, EAGLE_GID)
    server.listen(8)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=handle_control, args=(conn,), daemon=True).start()


def portal_server():
    while True:
        if wlan_ip() == PORTAL_IP:
            try:
                server = PortalHTTPServer((PORTAL_IP, PORTAL_PORT), PortalHandler)
                print("portal listening on http://%s/" % PORTAL_IP, flush=True)
                server.serve_forever()
            except OSError as error:
                print("portal bind failed", error.errno, flush=True)
        time.sleep(2)


def https_server():
    if not (CERT_FILE.is_file() and KEY_FILE.is_file()):
        print("portal https disabled: certificate missing", flush=True)
        return
    while True:
        if wlan_ip() == PORTAL_IP:
            try:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.load_cert_chain(str(CERT_FILE), str(KEY_FILE))
                server = PortalTLSServer((PORTAL_IP, 443), PortalHandler, context)
                print("portal listening on https://%s/" % PORTAL_IP, flush=True)
                server.serve_forever()
            except (OSError, ssl.SSLError) as error:
                print("portal https failed", type(error).__name__, flush=True)
        time.sleep(2)


def wait_for_manager():
    deadline = time.time() + 45
    while time.time() < deadline:
        code, out, _ = run(["nmcli", "-t", "-f", "DEVICE", "dev", "status"], timeout=5)
        if code == 0 and "wlan0" in out:
            return True
        time.sleep(1)
    return False


def main():
    global HOTSPOT_UUID, HOTSPOT_SSID
    if os.geteuid() != 0:
        sys.exit("eagle-netd must run as root")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(STATE_DIR, 0o755)
    save_state(mode="starting", ssid=None, ip=PORTAL_IP, error=None)
    if not wait_for_manager():
        sys.exit("NetworkManager wlan0 not ready")
    load_scan()
    set_all_autoconnect_off()
    hotspot = hotspot_profile()
    if not hotspot:
        sys.exit("hotspot profile OrinHotspot not found")
    HOTSPOT_UUID = hotspot["uuid"]
    HOTSPOT_SSID = hotspot["ssid"]
    if not hotspot_active():
        state, _ = device_wifi()
        if state != 100:
            scanned = scan_wifi()
            if scanned:
                save_scan(scanned)
        ok, error = activate_hotspot()
        if ok:
            save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error=None)
            restart_eagle()
        else:
            save_state(mode="starting", ssid=None, ip=PORTAL_IP, error=error)
    else:
        save_state(mode="hotspot", ssid=None, ip=PORTAL_IP, error=None)
    threading.Thread(target=control_server, daemon=True).start()
    threading.Thread(target=portal_server, daemon=True).start()
    threading.Thread(target=https_server, daemon=True).start()
    print("eagle-netd ready", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
