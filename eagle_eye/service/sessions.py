"""One camera, one owner. Only the monitor reaps the worker and releases the table."""
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import secrets
import socket
import select
import subprocess
import threading
import time

from analysis import AnalysisFeed, MatchAnalysis

POWER_SOCKET = Path("/run/eagle-power/lease")


class PowerUnavailable(RuntimeError):
    """The board could not confirm MAXN before opening the camera."""


def acquire_maxn(cpu_khz=0):
    presets = {0: b"0", 1804800: b"1", 1651200: b"2", 1497600: b"3"}
    if cpu_khz not in presets:
        raise PowerUnavailable("不支持的 CPU 频率设置")
    if not POWER_SOCKET.is_socket():
        raise PowerUnavailable("高性能服务未就绪，请先安装或启动 eagle-power。本场未开始计时。")
    conn = socket.socket(socket.AF_UNIX)
    try:
        conn.settimeout(30)
        conn.connect(str(POWER_SOCKET))
        if cpu_khz:
            conn.sendall(presets[cpu_khz])
        expected = b"LIMIT" if cpu_khz else b"MAXN1"
        if conn.recv(5, socket.MSG_WAITALL) != expected:
            raise ConnectionError("MAXN verification failed")
        return conn
    except OSError as exc:
        conn.close()
        raise PowerUnavailable("MAXN 或固定时钟未确认，请检查 eagle-power 日志。本场未开始计时。") from exc


class EventFeed:
    def __init__(self, poll=0.12):
        self.condition = threading.Condition()
        self.path = None
        self.events = []
        self.next_seq = 1
        self.poll = poll
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_path(self, path):
        with self.condition:
            self.path = Path(path) if path else None
            self.position = 0
            self.buffer = b""
            self.events = []
            self.keys = set()
            self.errors = 0
            self.condition.notify_all()

    def _parse(self):
        if not self.path or not self.path.exists():
            return
        with self.path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size < self.position:
                self.position, self.buffer = 0, b""
            handle.seek(self.position)
            chunk = handle.read(1024 * 1024)
            # Cursor counts bytes read, even for partial or invalid records.
            self.position = handle.tell()
        if not chunk:
            return
        lines = (self.buffer + chunk).split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line.decode("utf-8"))
                if not all(math.isfinite(event[k]) for k in ("x", "y")):
                    raise ValueError
                key = (event.get("video_id"), event.get("frame_id"), event["x"], event["y"])
                if key[1] is not None:
                    if key in self.keys:
                        continue
                    self.keys.add(key)
            except (ValueError, KeyError, TypeError, OverflowError):
                self.errors += 1
                continue
            event.update(seq=self.next_seq, ts=time.time(), total=len(self.events) + 1)
            self.next_seq += 1
            self.events.append(event)
        self.condition.notify_all()

    def _run(self):
        while not self.stopping.wait(self.poll):
            with self.condition:
                try:
                    self._parse()
                except OSError:
                    self.errors += 1

    def since(self, seq):
        with self.condition:
            return self.events[max(0, len(self.events) - (self.next_seq - 1 - seq)):]

    def wait(self, seq, timeout=5):
        with self.condition:
            self.condition.wait_for(lambda: self.next_seq > seq + 1 or self.stopping.is_set(),
                                    timeout=timeout)
            return self.since(seq)

    def close(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=1)


def media_ready(config, path):
    conn = HTTPConnection("127.0.0.1", config["media_api_port"], timeout=0.7)
    try:
        conn.request("GET", "/v3/paths/get/" + path)
        response = conn.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read())
        return bool(data.get("online", data.get("ready", False)))
    except (OSError, ValueError, ConnectionError):
        return False
    finally:
        conn.close()


def wifi_ip():
    try:
        import fcntl
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            address = fcntl.ioctl(sock, 0x8915, b"wlan0".ljust(256, b"\0"))
            return socket.inet_ntoa(address[20:24])
    except (ImportError, OSError):
        return None


def cooling_metrics(root=Path("/sys/class/hwmon")):
    values = {}
    for monitor in root.glob("hwmon*"):
        try:
            name = (monitor / "name").read_text().strip()
            if name == "pwm_tach":
                values["fan_rpm"] = int((monitor / "rpm").read_text())
            elif name == "soctherm_oc":
                for key in ("oc1", "oc2", "oc3"):
                    values[key] = int((monitor / (key + "_event_cnt")).read_text())
        except (OSError, ValueError):
            pass
    return values


def sensors():
    values = cooling_metrics()
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
            if name in ("CPU-therm", "GPU-therm"):
                values[name[:3].lower()] = round(int((zone / "temp").read_text()) / 1000, 1)
        except (ValueError, OSError):
            pass
    for rail in Path("/sys/bus/i2c/drivers").glob("ina3221*/1-0040/hwmon/*"):
        try:
            mv = int((rail / "in1_input").read_text())
            ma = int((rail / "curr1_input").read_text())
            values["watts"] = round(mv * ma / 1e6, 1)
        except (ValueError, OSError):
            pass
    try:
        values["watts"] = float(Path("/run/eagle-power/watts").read_text())
    except (ValueError, OSError):
        pass
    return values


class SessionManager:
    def __init__(self, config, feed, runner=None):
        self.config, self.feed = config, feed
        self.runner = runner or self._spawn
        self.require_media = runner is None
        self.lock = threading.RLock()
        self.match = MatchAnalysis()
        self.analysis_feed = AnalysisFeed(on_record=self.match.ingest)
        self.state = "idle"
        self.session_id = self.session_dir = self.ends_at = self.minutes = None
        self.proc = self.monitor = self.token = None
        self.error = self.reason = ""
        self.health = {}
        self.viewers = {}
        self.closing = False
        self.power = None
        self.initial_oc = {}

    def _worker_command(self, minutes):
        env = dict(os.environ)
        env.update(self.config["worker_env"])
        env["EAGLE_READ_DEPTH"] = str(self.config.get("read_depth", 8))
        # Reserve the full capacity up front so extensions preserve stream and detector state.
        env.update(SESSION_DIR=str(self.session_dir), SESSION_MINUTES=str(minutes),
                   SESSION_FRAMES=str((self.config["max_minutes"] + 2) * 60 * 30),
                   EAGLE_HEARTBEAT=str(self.session_dir / "health.json"),
                   EAGLE_OVERLAY_MS=str(self.config["video_delay_ms"]),
                   STREAM_RTMP="rtmp://127.0.0.1:1935/" + self.media_path,
                   STREAM_SIZE=self.config["stream"]["size"],
                   STREAM_BITRATE=str(self.config["stream"]["bitrate"]))
        analysis = self.config.get("analysis") or {}
        env["EAGLE_ANALYSIS"] = "1" if analysis.get("enabled", True) else "0"
        env["EAGLE_ANALYSIS_POSE_EVERY"] = str(analysis.get("pose_every", 15))
        env["EAGLE_ANALYSIS_TOPDOWN_EVERY"] = str(analysis.get("topdown_every", 4))
        command = ["bash", str(Path(__file__).resolve().with_name("session.sh"))]
        if self.config.get("worker_cpus"):
            command = ["taskset", "-c", self.config["worker_cpus"]] + command
        return command, env

    @property
    def media_path(self):
        return self.config["stream_path"] + "_" + str(self.session_id)

    def _spawn(self, minutes):
        self.power = acquire_maxn(self.config.get("cpu_khz", 0))
        command, env = self._worker_command(minutes)
        with (self.session_dir / "worker.log").open("ab") as log:
            return subprocess.Popen(command, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)

    def _valid(self, minutes):
        return type(minutes) is int and 1 <= minutes <= self.config["max_minutes"]

    def start(self, minutes):
        with self.lock:
            if not self._valid(minutes):
                return False, "时长应为 1 至 %d 分钟的整数" % self.config["max_minutes"]
            if self.closing or self.state != "idle":
                return False, "球桌正在使用，请稍后重试"
            self.state = "starting"
            self.minutes = minutes
            self.session_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
            self.session_dir = Path(self.config["session_root"]) / self.session_id
            self.token = secrets.token_urlsafe(24)
            self.health, self.viewers = {}, {}
            self.error = self.reason = ""
            self.started = time.monotonic()
            self.ends_at = None
            self.stop_requested = threading.Event()
            try:
                self.session_dir.mkdir(parents=True, mode=0o700)
                self.feed.set_path(self.session_dir / "results" / "online.jsonl")
                self.match.reset()
                self.analysis_feed.set_path(self.session_dir / "results" / "analysis.jsonl")
                self.initial_oc = cooling_metrics()
                self.proc = self.runner(minutes)
            except Exception as exc:
                self._release()
                self.state, self.token = "idle", None
                self.error = str(exc) if isinstance(exc, PowerUnavailable) else "启动失败，请检查存储和运行环境"
                print("worker startup:", exc, flush=True)
                return False, self.error
            if not self.require_media:
                self._ready()
            self.monitor = threading.Thread(target=self._watch, daemon=True)
            self.monitor.start()
            return True, self.session_id

    def _ready(self):
        self.state = "running"
        self.ends_at = time.monotonic() + self.minutes * 60

    def _release(self):
        if self.power:
            self.power.close()
            self.power = None

    def extend(self, minutes, session_id):
        with self.lock:
            if not self._valid(minutes) or self.state != "running" or session_id != self.session_id:
                return False, "场次或时长无效"
            if time.monotonic() >= self.ends_at:
                return False, "本场已结束"
            if self.minutes + minutes > self.config["max_minutes"]:
                return False, "累计时长不能超过 %d 分钟" % self.config["max_minutes"]
            self.minutes += minutes
            self.ends_at += minutes * 60
            return True, "已续时"

    def _check(self):
        if self.power and select.select([self.power], [], [], 0)[0]:
            with self.lock:
                if self.state != "stopping":
                    self._request_stop("高性能模式意外退出，请检查电源服务", True)
            return
        path = self.session_dir / "health.json"
        try:
            data = json.loads(path.read_text())
        except (ValueError, OSError):
            data = {}
        now = time.monotonic()
        if data.get("processed", 0) > self.health.get("processed", 0):
            self.last_frame = now
        if data.get("stream", {}).get("written", 0) > self.health.get("stream", {}).get("written", 0):
            self.last_write = now
        fresh = now - self.last_frame < 4
        live = fresh and now - self.last_write < 4 and media_ready(self.config, self.media_path)
        board = sensors()
        for key in ("oc1", "oc2", "oc3"):
            if key in board and key in self.initial_oc:
                data[key] = max(0, board[key] - self.initial_oc[key])
        if data.get("processed", 0) > self.health.get("processed", 0):
            try:
                with (self.session_dir / "telemetry.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(ts=time.time(), sensors=board, health=data, media=live)) + "\n")
            except OSError as exc:
                print("telemetry:", exc, flush=True)
        with self.lock:
            self.health = {**data, "camera": fresh, "media": live}
            if self.state == "starting" and live:
                self._ready()
            if live:
                self.last_live = now
            if self.state == "starting" and now - self.started > self.config["startup_timeout"]:
                self._request_stop("启动超时，请检查摄像头、引擎和媒体服务", True)
            if self.state == "running" and now - self.last_live > self.config["stall_timeout"]:
                self._request_stop("视频流中断" if fresh else "相机或推理停止更新", True)

    def _request_stop(self, reason, error=False):
        self.state, self.token, self.reason = "stopping", None, reason
        if error:
            self.error = reason
        self.stop_requested.set()

    def _watch(self):
        proc = self.proc
        self.last_live = self.started
        self.last_frame = self.last_write = float("-inf")
        next_check = 0
        try:
            while not self.stop_requested.is_set():
                if proc.poll() is not None:
                    with self.lock:
                        if self.state != "stopping":
                            self._request_stop("推理进程提前退出，代码 %s，请查看 worker.log" % proc.returncode, True)
                    break
                now = time.monotonic()
                if self.require_media and now >= next_check:
                    self._check()
                    next_check = now + 1
                with self.lock:
                    if self.state == "running" and time.monotonic() >= self.ends_at:
                        self._request_stop("已到时")
                self.stop_requested.wait(self.config["deadline_poll"])
        except Exception as exc:
            print("monitor:", exc, flush=True)
            with self.lock:
                self._request_stop("监控异常，已停止本场", True)
        finally:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                except ProcessLookupError:
                    pass
            with self.lock:
                self._release()
                try:
                    self.analysis_feed.sync()
                    with self.feed.condition:
                        self.feed._parse()
                    summary = dict(session_id=self.session_id, minutes=self.minutes, events=len(self.feed.events),
                                   reason=self.reason, error=self.error, last_health=self.health,
                                   analysis=self.match.summary(self.feed.since(0)))
                    (self.session_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False),
                                                                   encoding="utf-8")
                except OSError as exc:
                    print("session summary:", exc, flush=True)
                self.proc = self.token = self.ends_at = None
                self.viewers.clear()
                self.state = "idle"

    def stop(self, session_id=None):
        with self.lock:
            if self.state not in ("starting", "running") or (session_id is not None and session_id != self.session_id):
                return False, "当前场次已变更"
            self._request_stop("手动结束")
            monitor = self.monitor
        monitor.join(timeout=9)
        return True, "已请求停止"

    def close(self):
        with self.lock:
            self.closing = True
        self.stop()
        if self.monitor:
            self.monitor.join(timeout=10)
        self.analysis_feed.close()

    def analysis_snapshot(self):
        with self.lock:
            session_dir = self.session_dir
        if not session_dir:
            return self.match.empty_snapshot()
        return self.match.snapshot(self.feed.since(0), session_dir)

    def analysis_topdown_path(self):
        with self.lock:
            session_dir = self.session_dir
        if not session_dir:
            return None
        path = session_dir / "results" / "topdown.jpg"
        return path if path.is_file() else None

    def allowed(self, token):
        with self.lock:
            return bool(self.token and self.state == "running" and time.monotonic() < self.ends_at
                        and token.isascii() and secrets.compare_digest(token, self.token))

    def status(self, viewer=None):
        with self.lock:
            now = time.monotonic()
            self.viewers = {k: t for k, t in self.viewers.items() if now - t < 12}
            if viewer:
                self.viewers[viewer] = now
            info = dict(state=self.state, session_id=self.session_id, minutes=self.minutes,
                        remaining_s=max(0, math.ceil(round(self.ends_at - now, 6))) if self.ends_at else 0,
                        events=len(self.feed.events), video_delay_ms=self.config["video_delay_ms"])
            if viewer is not None:
                return info
            return dict(info, health=self.health if self.proc else {}, sensors=sensors(),
                        maxn=bool(self.power), power_available=POWER_SOCKET.is_socket(), wifi_ip=wifi_ip(),
                        cpu_khz=self.config.get("cpu_khz", 0), read_depth=self.config.get("read_depth", 8),
                        error=self.error, reason=self.reason, viewers=len(self.viewers),
                        max_minutes=self.config["max_minutes"], event_errors=getattr(self.feed, "errors", 0),
                        watch_path="/v/" + self.token + "/" if self.state == "running" else None,
                        webrtc_port=self.config["webrtc_port"], hls_port=self.config["hls_port"],
                        stream_path=self.config["stream_path"])
