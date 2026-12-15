"""Background job queue for cloud post-match analysis."""

import copy
import json
import os
from pathlib import Path
import queue
import threading
import time
import traceback
import uuid

from .pipeline import analyze_video
from .pose import PoseEstimator, resolve_model

try:
    import onnxruntime as ort
except ImportError:
    ort = None


def _iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class JobManager:
    def __init__(self, config, estimator_factory=None):
        self.config = dict(config)
        self.storage_dir = Path(self.config["storage_dir"]).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "jobs").mkdir(parents=True, exist_ok=True)
        self.estimator_factory = estimator_factory
        self.estimator = None
        self.estimator_error = None
        self.lock = threading.RLock()
        self.jobs = {}
        self.paths = {}
        self.queue = queue.Queue()
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self._worker_loop, name="cloud-review-worker",
                                       daemon=True)
        self.worker.start()

    def close(self):
        self.stopping.set()
        self.queue.put(None)
        self.worker.join(timeout=2)

    def new_job_id(self):
        return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    def job_dir(self, job_id):
        return self.storage_dir / "jobs" / job_id

    def _persist(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            paths = self.paths.get(job_id)
        if job is None or paths is None:
            return
        try:
            _atomic_write(paths["job_dir"] / "job.json", job)
        except OSError:
            pass

    def _snapshot_locked(self, job_id):
        return copy.deepcopy(self.jobs[job_id])

    def _validate_sidecar(self, value, label, required=False):
        if value in (None, ""):
            if required:
                raise ValueError(f"{label} is required")
            return None
        path = Path(value).resolve()
        if not path.is_file():
            raise ValueError(f"{label} does not exist: {value}")
        return path

    def _check_input_root(self, path, label):
        if not self.config.get("input_root"):
            return
        roots = [Path(self.config["input_root"]).resolve(), self.storage_dir]
        for root_path in roots:
            try:
                common = os.path.commonpath([str(root_path), str(path)])
            except ValueError:
                continue
            if Path(common) == root_path:
                return
        raise ValueError(f"{label} is outside input_root")

    def submit(self, video_path, analysis_path=None, online_path=None, stride=None,
               max_frames=None, render_overlay=None, swing_threshold=None,
               job_id=None, job_dir=None):
        video = Path(video_path).resolve()
        if not video.is_file():
            raise ValueError(f"video_path does not exist: {video_path}")
        self._check_input_root(video, "video_path")
        analysis = self._validate_sidecar(analysis_path, "analysis_path")
        online = self._validate_sidecar(online_path, "online_path")
        if analysis is not None:
            self._check_input_root(analysis, "analysis_path")
        if online is not None:
            self._check_input_root(online, "online_path")
        stride = int(self.config.get("default_stride", 2)) if stride is None else int(stride)
        if not (1 <= stride <= 300):
            raise ValueError("stride must be between 1 and 300")
        if max_frames is not None:
            max_frames = int(max_frames)
            if max_frames < 1:
                raise ValueError("max_frames must be positive")
        threshold = float(self.config.get("swing_threshold", 5.0)
                          if swing_threshold is None else swing_threshold)
        if not (threshold > 0):
            raise ValueError("swing_threshold must be positive")
        if render_overlay is None:
            render_overlay = bool(self.config.get("default_render_overlay", False))
        with self.lock:
            job_id = job_id or self.new_job_id()
            if job_id in self.jobs:
                raise ValueError(f"job already exists: {job_id}")
            job_directory = Path(job_dir).resolve() if job_dir else self.job_dir(job_id)
            job_directory.mkdir(parents=True, exist_ok=True)
            job = {
                "id": job_id,
                "status": "queued",
                "stage": "queued",
                "created_at": _iso_now(),
                "started_at": None,
                "finished_at": None,
                "processed_frames": 0,
                "total_frames": None,
                "percent": None,
                "error": None,
                "request": {
                    "video_name": video.name,
                    "analysis_sidecar": analysis is not None,
                    "online_sidecar": online is not None,
                    "stride": stride,
                    "max_frames": max_frames,
                    "render_overlay": bool(render_overlay),
                    "swing_threshold": threshold,
                },
                "artifacts": {},
                "summary": None,
            }
            self.jobs[job_id] = job
            self.paths[job_id] = {
                "job_dir": job_directory,
                "video": video,
                "analysis": analysis,
                "online": online,
                "stride": stride,
                "max_frames": max_frames,
                "render_overlay": bool(render_overlay),
                "swing_threshold": threshold,
            }
            self._persist(job_id)
        self.queue.put(job_id)
        with self.lock:
            return self._snapshot_locked(job_id)

    def snapshot(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                return None
            return self._snapshot_locked(job_id)

    def list_jobs(self):
        with self.lock:
            return [copy.deepcopy(job) for _, job in sorted(self.jobs.items())]

    def artifact_path(self, job_id, name):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if name not in job.get("artifacts", {}).values():
                return None
            directory = self.paths[job_id]["job_dir"]
        path = (directory / name).resolve()
        try:
            common = os.path.commonpath([str(directory.resolve()), str(path)])
        except ValueError:
            return None
        if Path(common) != directory.resolve() or not path.is_file():
            return None
        return path

    def _update(self, job_id, persist=True, **fields):
        with self.lock:
            job = self.jobs.get(job_id)
            paths = self.paths.get(job_id)
            if job is None or paths is None:
                return
            job.update(fields)
            snapshot = copy.deepcopy(job)
            directory = paths["job_dir"]
        if persist:
            try:
                _atomic_write(directory / "job.json", snapshot)
            except OSError:
                pass

    def _get_estimator(self):
        with self.lock:
            if self.estimator is not None:
                return self.estimator
        try:
            if self.estimator_factory is not None:
                estimator = self.estimator_factory()
            else:
                config = self.config
                estimator = PoseEstimator(
                    model=config.get("model"),
                    split_dir=config.get("split_dir"),
                    providers=config.get("providers"),
                    threads=config.get("threads", 0),
                    decode_threads=config.get("decode_threads", 1),
                    require_cuda=config.get("require_cuda", False),
                )
        except Exception as exc:
            with self.lock:
                self.estimator_error = str(exc)
            raise
        with self.lock:
            self.estimator = estimator
            self.estimator_error = None
        return estimator

    def _worker_loop(self):
        while not self.stopping.is_set():
            try:
                job_id = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job_id is None:
                break
            try:
                self._run_job(job_id)
            finally:
                self.queue.task_done()

    def _run_job(self, job_id):
        with self.lock:
            paths = self.paths.get(job_id)
        if paths is None:
            return
        self._update(job_id, status="running", stage="loading_model", started_at=_iso_now())
        last_persist = [0.0]

        def progress(stage, processed, total):
            percent = round(100.0 * processed / total, 1) if total else None
            now = time.monotonic()
            persist = stage != "analyzing" or now - last_persist[0] >= 2.0
            if persist:
                last_persist[0] = now
            self._update(job_id, persist=persist, stage=stage,
                         processed_frames=int(processed),
                         total_frames=int(total) if total else None,
                         percent=percent)

        try:
            estimator = self._get_estimator()
            report = analyze_video(
                paths["video"], paths["job_dir"], estimator,
                analysis_path=paths["analysis"], online_path=paths["online"],
                stride=paths["stride"], max_frames=paths["max_frames"],
                swing_threshold=paths["swing_threshold"],
                render_overlay=paths["render_overlay"], progress=progress)
            job_directory = paths["job_dir"]
            artifacts = {
                key: name for key, name in report.get("artifacts", {}).items()
                if (job_directory / name).is_file()
            }
            summary = {
                "frames_read": report["video"]["frames_read"],
                "duration_s": report["video"]["duration_s"],
                "pose_frames": report["video"]["pose_frames"],
                "swings": len(report["swings"]),
                "players": {
                    side: {
                        "present": bool(report["players"][side].get("present")),
                        "samples": report["players"][side].get("samples", 0),
                        "swings": report["players"][side].get("swings", 0),
                    } for side in ("left", "right")
                },
                "table_ready": report["source"]["table_ready"],
                "warnings": report["warnings"],
            }
            self._update(job_id, status="done", stage="done", percent=100,
                         finished_at=_iso_now(), artifacts=artifacts, summary=summary)
        except Exception as exc:
            traceback.print_exc()
            self._update(job_id, status="error", stage="error", error=str(exc),
                         finished_at=_iso_now())

    def report(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                return None
            directory = self.paths[job_id]["job_dir"]
        path = directory / "report.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def health_info(self):
        with self.lock:
            loaded = self.estimator.info if self.estimator is not None else None
            error = self.estimator_error
            counts = {}
            for job in self.jobs.values():
                counts[job["status"]] = counts.get(job["status"], 0) + 1
        resolved = None
        try:
            source = resolve_model(
                model=self.config.get("model"),
                split_dir=self.config.get("split_dir"),
            )
            resolved = {"mode": source["mode"], "path": str(source["path"])}
        except Exception as exc:
            error = error or str(exc)
        available = ort.get_available_providers() if ort is not None else []
        return {
            "ok": True,
            "service": "cloud_review",
            "storage_dir": str(self.storage_dir),
            "model": {
                "resolved": resolved,
                "loaded": loaded is not None,
                "info": loaded,
                "last_error": error,
            },
            "providers_available": available,
            "require_cuda": bool(self.config.get("require_cuda", False)),
            "defaults": {
                "stride": self.config.get("default_stride", 2),
                "swing_threshold": self.config.get("swing_threshold", 5.0),
                "render_overlay": bool(self.config.get("default_render_overlay", False)),
            },
            "jobs": counts,
        }
