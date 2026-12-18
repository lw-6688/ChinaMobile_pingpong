"""One camera, one owner. Only the monitor reaps the worker and releases the table."""
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
import shutil
import os
from pathlib import Path
import secrets
import socket
import select
import subprocess
import threading
import time
from urllib.parse import urlsplit

from analysis import AnalysisFeed, MatchAnalysis

POWER_SOCKET = Path("/run/eagle-power/lease")
RECORD_PATH_FORMAT = "%Y-%m-%d_%H-%M-%S-%f-%z"
RECORD_SEGMENT_DURATION = "4h"
RECORD_DELETE_AFTER = "72h"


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


def media_request(config, method, resource, payload=None, timeout=2.0):
    conn = HTTPConnection("127.0.0.1", config["media_api_port"], timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, resource, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read(1024 * 1024)
        try:
            data = json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, UnicodeDecodeError):
            data = {"raw": raw.decode("utf-8", "replace")}
        return response.status, data
    except (OSError, ValueError, HTTPException):
        return 0, {"error": "media service unavailable"}
    finally:
        conn.close()


def media_ready(config, path):
    status, data = media_request(config, "GET", "/v3/paths/get/" + path, timeout=0.7)
    if status != 200 or not isinstance(data, dict):
        return False
    return bool(data.get("online", data.get("ready", False)))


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
        self.recording = {"active": False, "started_at": None, "error": None}
        self.auto_record_tried = False
        self.upload = self._empty_upload()
        self.upload_serial = 0

    @staticmethod
    def _empty_upload():
        return {"id": None, "status": "idle", "percent": 0, "session_id": None,
                "file": None, "bytes": 0, "job_id": None, "message": "", "error": None}

    def _recording_dir(self):
        return self.session_dir / "recording" if self.session_dir else None

    def _recording_files_locked(self):
        directory = self._recording_dir()
        files = []
        if directory and directory.is_dir():
            try:
                entries = list(directory.iterdir())
            except OSError:
                entries = []
            for path in entries:
                if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".mp4":
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files.append({"name": path.name, "bytes": stat.st_size, "mtime": stat.st_mtime})
        files.sort(key=lambda item: (item["mtime"], item["name"]))
        return files

    @staticmethod
    def _recording_config(directory):
        return {
            "record": True,
            "recordPath": str(directory / ("%path-" + RECORD_PATH_FORMAT)),
            "recordFormat": "fmp4",
            "recordSegmentDuration": RECORD_SEGMENT_DURATION,
            "recordDeleteAfter": RECORD_DELETE_AFTER,
        }

    def _disable_recording_locked(self, path):
        if not path:
            return False
        code,_ = media_request(self.config, "PATCH", "/v3/config/paths/patch/"+path,
                               {"record":False}, timeout=2.0)
        if not 200 <= code < 300:
            return False
        media_request(self.config,"DELETE","/v3/config/paths/delete/"+path,timeout=1.5)
        return True

    def start_recording(self, session_id=None):
        with self.lock:
            if self.state != "running":
                return False, "本场就绪后才能开始录像"
            if session_id is not None and session_id != self.session_id:
                return False, "场次已变更，请刷新管理页"
            if self.recording.get("active"):
                return True, "正在录像"
            if not self.session_dir:
                return False, "暂无可用场次"
            if shutil.disk_usage(self.session_dir).free < 256*1024**2:
                self.recording["error"]="剩余空间不足 256 MiB，未开始录像"
                return False,self.recording["error"]
            baseline=sum(x["bytes"] for x in self._recording_files_locked())
            directory = self._recording_dir()
            try:
                directory.mkdir(parents=True, mode=0o700, exist_ok=True)
            except OSError:
                return False, "无法创建录像目录，请检查存储空间"
            path = self.media_path
            payload = self._recording_config(directory)
            status, data = media_request(self.config, "POST", "/v3/config/paths/add/" + path,
                                         payload, timeout=2.0)
            add_error = (data or {}).get("error") if isinstance(data, dict) else None
            if status != 200:
                status, data = media_request(self.config, "PATCH",
                                             "/v3/config/paths/patch/" + path, payload, timeout=2.0)
                patch_error = (data or {}).get("error") if isinstance(data, dict) else None
                if status != 200:
                    add_error = patch_error or add_error
            if status != 200:
                self.recording["error"] = add_error or "media service unavailable"
                return False, "录像服务未就绪，请稍后重试"
            self.recording = {"active": True, "started_at": time.time(), "error": None}
            self.auto_record_tried=True
            self.recording.update(last_bytes=baseline, growth_at=None)
            return True, "已请求录像，等待文件写入"

    def stop_recording(self, session_id=None):
        with self.lock:
            if session_id is not None and session_id != self.session_id:
                return False, "场次已变更，请刷新管理页"
            if not self.recording.get("active"):
                return False, "当前没有正在进行的录像"
            if not self._disable_recording_locked(self.media_path if self.session_id else None):
                self.recording["error"]="停止未确认，请检查媒体服务后重试"
                return False,self.recording["error"]
            self.recording.update(active=False, error=None)
            return True, "录像已停止"

    def _recording_status_locked(self):
        files = self._recording_files_locked()
        active = bool(self.recording.get("active") and self.state in ("starting", "running"))
        size=sum(item["bytes"] for item in files)
        phase="idle"
        if active:
            now=time.time()
            if size>self.recording.get("last_bytes",0):
                self.recording["growth_at"]=now
            self.recording["last_bytes"]=size
            growth=self.recording.get("growth_at")
            phase="writing" if growth else "pending"
            if now-(growth or self.recording["started_at"])>12:
                phase="stalled"
        return {
            "phase":phase,
            "active": active,
            "started_at": self.recording.get("started_at"),
            "bytes": sum(item["bytes"] for item in files),
            "files": files,
            "error": self.recording.get("error"),
        }

    def _update_upload(self, upload_id, **fields):
        with self.lock:
            if self.upload.get("id") == upload_id:
                self.upload.update(fields)

    def start_upload(self, session_id=None, filename=None):
        with self.lock:
            if self.upload.get("status") == "uploading":
                return False, "正在上传，请稍候"
            if session_id is not None and session_id != self.session_id:
                return False, "场次已变更，请刷新管理页"
            if self.recording.get("active"):
                return False, "请先停止录像再上传"
            if not self.session_dir or not self.session_dir.is_dir():
                return False, "暂无可上传的场次"
            files = self._recording_files_locked()
            if not files:
                return False, "本场还没有录像文件"
            if self.state not in ("idle","running"):
                return False,"请等待本场状态稳定"
            if not filename and len(files)>1:
                return False,"请指定要上传的录像片段"
            latest=next((f for f in files if not filename or f["name"]==filename),None)
            if not latest or not latest["bytes"]:
                return False,"录像不存在或文件为空"
            video_path = self._recording_dir() / latest["name"]
            cloud = self.config.get("cloud") or {}
            url = str(cloud.get("url") or "").strip()
            if not url:
                return False, "云端上传未配置"
            results = self.session_dir / "results"
            analysis_path = results / "analysis.jsonl"
            online_path = results / "online.jsonl"
            # A whole-session sidecar must not be attached to a partial recording.
            if len(files)>1 or self.state!="idle":
                analysis_path=online_path=None
            self.upload_serial += 1
            upload_id = self.upload_serial
            self.upload = {
                "id": upload_id, "status": "uploading", "percent": 0,
                "session_id": self.session_id, "file": latest["name"],
                "bytes": latest["bytes"], "job_id": None,
                "message": "正在上传", "error": None,
            }
            thread = threading.Thread(
                target=self._upload_worker,
                args=(upload_id, url, str(cloud.get("token") or ""), video_path,
                      str(analysis_path) if analysis_path and analysis_path.is_file() else None,
                      str(online_path) if online_path and online_path.is_file() else None,
                      int(cloud.get("stride", 2)), bool(cloud.get("render_overlay", False)),
                      float(cloud.get("timeout", 600))),
                daemon=True)
            thread.start()
            return True, "已开始上传"

    def _upload_worker(self, upload_id, url, token, video_path, analysis_path,
                       online_path, stride, render_overlay, timeout):
        connection = None
        try:
            parsed = urlsplit(url)
            scheme = parsed.scheme.lower()
            if scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("云端地址需为 http 或 https")
            port = parsed.port or (443 if scheme == "https" else 80)
            base = parsed.path.rstrip("/")
            target = base if base.endswith("/api/jobs") else base + "/api/jobs"
            if parsed.query:
                target += "?" + parsed.query
            boundary = "----eagle" + secrets.token_hex(16)
            parts = []
            for name, value in (("stride", str(stride)),
                                ("render_overlay", "1" if render_overlay else "0")):
                header = ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n"
                          % (boundary, name)).encode("utf-8")
                parts.append((header, value.encode("utf-8"), b"\r\n", None))
            uploads = [("video", Path(video_path), "video/mp4")]
            if analysis_path:
                uploads.append(("analysis", Path(analysis_path), "application/json"))
            if online_path:
                uploads.append(("online", Path(online_path), "application/json"))
            for name, path, content_type in uploads:
                header = ("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\n"
                          "Content-Type: %s\r\n\r\n" % (boundary, name, path.name, content_type)
                          ).encode("utf-8")
                parts.append((header, path, b"\r\n", path.stat().st_size))
            closing = ("--%s--\r\n" % boundary).encode("utf-8")
            total = sum(len(header) + (size if size is not None else len(body)) + len(tail)
                        for header, body, tail, size in parts) + len(closing)
            connection_class = HTTPSConnection if scheme == "https" else HTTPConnection
            connection = connection_class(parsed.hostname, port, timeout=timeout)
            connection.putrequest("POST", target)
            connection.putheader("Content-Type", "multipart/form-data; boundary=" + boundary)
            connection.putheader("Content-Length", str(total))
            connection.putheader("Accept", "application/json")
            if token:
                connection.putheader("X-API-Key", token)
            connection.endheaders()
            sent = 0
            last_percent = -1

            def report_progress():
                nonlocal last_percent
                percent = min(99, int(sent * 100 / total)) if total else 0
                if percent != last_percent:
                    last_percent = percent
                    self._update_upload(upload_id, percent=percent,
                                        message="正在上传 %d%%" % percent)

            for header, body, tail, size in parts:
                connection.send(header)
                sent += len(header)
                if size is None:
                    connection.send(body)
                    sent += len(body)
                else:
                    with body.open("rb") as handle:
                        while True:
                            chunk = handle.read(256 * 1024)
                            if not chunk:
                                break
                            connection.send(chunk)
                            sent += len(chunk)
                            report_progress()
                connection.send(tail)
                sent += len(tail)
                report_progress()
            connection.send(closing)
            response = connection.getresponse()
            raw = response.read(1024 * 1024)
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except (ValueError, UnicodeDecodeError):
                payload = {}
            if response.status < 200 or response.status >= 300 or not payload.get("ok"):
                message = payload.get("error") or ("云端返回 HTTP %s" % response.status)
                raise RuntimeError(str(message))
            job = payload.get("job") or {}
            job_id = job.get("id")
            self._update_upload(upload_id, status="done", percent=100, job_id=job_id,
                                message="已上传，云端任务 " + str(job_id or ""), error=None)
        except Exception as exc:
            self._update_upload(upload_id, status="error", message="上传失败", error=str(exc))
        finally:
            if connection is not None:
                connection.close()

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
            if self.upload.get("status")=="uploading":
                return False,"请等待上一场录像上传完成"
            self.state = "starting"
            self.minutes = minutes
            self.session_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
            self.session_dir = Path(self.config["session_root"]) / self.session_id
            self.token = secrets.token_urlsafe(24)
            self.health, self.viewers = {}, {}
            self.recording = {"active": False, "started_at": None, "error": None}
            self.auto_attempts = 0
            self.retry_at = 0
            self.auto_record_tried = False
            self.upload = self._empty_upload()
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
        start_record = False
        with self.lock:
            self.health = {**data, "camera": fresh, "media": live}
            if self.state == "starting" and live:
                self._ready()
            if (self.state == "running" and not self.auto_record_tried and now >= self.retry_at
                    and self.config.get("auto_record", True)):
                self.auto_record_tried = True
                start_record = True
            if live:
                self.last_live = now
            if self.state == "starting" and now - self.started > self.config["startup_timeout"]:
                self._request_stop("启动超时，请检查摄像头、引擎和媒体服务", True)
            if self.state == "running" and now - self.last_live > self.config["stall_timeout"]:
                self._request_stop("视频流中断" if fresh else "相机或推理停止更新", True)
        if start_record:
            ok, message = self.start_recording(self.session_id)
            if not ok:
                with self.lock:
                    self.auto_attempts+=1
                    self.retry_at=time.monotonic()+4
                    self.auto_record_tried=self.auto_attempts>=3
                    self.recording["error"]=message
                print("auto-record:", message, flush=True)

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
            if self.recording.get("active"):
                if not self._disable_recording_locked(self.media_path if self.session_id else None):
                    self.recording["error"]="媒体服务未确认停止，请检查本地文件"
                with self.lock:
                    self.recording["active"] = False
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
            cloud = self.config.get("cloud") or {}
            return dict(info, health=self.health if self.proc else {}, sensors=sensors(),
                        maxn=bool(self.power), power_available=POWER_SOCKET.is_socket(), wifi_ip=wifi_ip(),
                        cpu_khz=self.config.get("cpu_khz", 0), read_depth=self.config.get("read_depth", 8),
                        error=self.error, reason=self.reason, viewers=len(self.viewers),
                        max_minutes=self.config["max_minutes"], event_errors=getattr(self.feed, "errors", 0),
                        watch_path="/v/" + self.token + "/" if self.state == "running" else None,
                        webrtc_port=self.config["webrtc_port"], hls_port=self.config["hls_port"],
                        stream_path=self.config["stream_path"],
                        recording=self._recording_status_locked(),
                        upload=dict(self.upload),
                        cloud={"configured": bool(str(cloud.get("url") or "").strip()),
                               "stride": cloud.get("stride", 2),
                               "render_overlay": bool(cloud.get("render_overlay", False))})
