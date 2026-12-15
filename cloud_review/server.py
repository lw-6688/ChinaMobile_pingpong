"""HTTP API for the cloud post-match review service."""

import argparse
import hmac
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from cloud_review.jobs import JobManager
else:
    from .jobs import JobManager

try:
    from flask import Flask, jsonify, request, send_file
except ImportError as exc:
    raise SystemExit("Flask is required: pip install -r cloud_review/requirements.txt") from exc

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}


def _env_bool(name, default=False):
    text = os.environ.get(name)
    if text is None:
        return default
    return text.strip().lower() in ("1", "true", "yes", "on")


def build_config(args=None):
    config = {
        "storage_dir": os.environ.get("CLOUD_STORAGE", str(Path(__file__).resolve().parent / "data")),
        "model": os.environ.get("RTMO_MODEL") or None,
        "split_dir": os.environ.get("RTMO_SPLIT_DIR") or None,
        "providers": os.environ.get("RTMO_PROVIDERS") or os.environ.get("CLOUD_PROVIDERS") or "auto",
        "threads": int(os.environ.get("CLOUD_THREADS", "0")),
        "decode_threads": int(os.environ.get("CLOUD_DECODE_THREADS", "1")),
        "require_cuda": _env_bool("CLOUD_REQUIRE_CUDA", False),
        "default_stride": int(os.environ.get("CLOUD_DEFAULT_STRIDE", "2")),
        "swing_threshold": float(os.environ.get("CLOUD_SWING_THRESHOLD", "5.0")),
        "input_root": os.environ.get("CLOUD_INPUT_ROOT") or None,
        "token": os.environ.get("CLOUD_TOKEN") or None,
        "max_upload_mb": int(os.environ.get("CLOUD_MAX_UPLOAD_MB", "2048")),
        "default_render_overlay": _env_bool("CLOUD_RENDER_OVERLAY", False),
        "host": os.environ.get("CLOUD_HOST", "0.0.0.0"),
        "port": int(os.environ.get("CLOUD_PORT", "8090")),
    }
    if args is not None:
        mapping = {
            "storage": "storage_dir", "model": "model", "split_dir": "split_dir",
            "providers": "providers", "threads": "threads",
            "decode_threads": "decode_threads", "require_cuda": "require_cuda",
            "default_stride": "default_stride", "swing_threshold": "swing_threshold",
            "input_root": "input_root", "token": "token", "max_upload_mb": "max_upload_mb",
            "host": "host", "port": "port",
        }
        for attr, key in mapping.items():
            value = getattr(args, attr, None)
            if value is not None:
                config[key] = value
    return config


def _parse_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError("invalid boolean value")


def _parse_int(value, name):
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _parse_float(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return number


def create_app(config=None, estimator_factory=None):
    cfg = build_config()
    if config:
        cfg.update(config)
    storage = Path(cfg["storage_dir"]).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    cfg["storage_dir"] = str(storage)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(cfg.get("max_upload_mb", 2048)) * 1024 * 1024
    try:
        app.json.ensure_ascii = False
    except AttributeError:
        pass
    manager = JobManager(cfg, estimator_factory=estimator_factory)
    app.extensions["cloud_review"] = {"manager": manager, "config": cfg}

    @app.before_request
    def _authorize():
        token = cfg.get("token")
        if not token or request.path == "/health":
            return None
        supplied = request.headers.get("X-API-Key", "")
        authorization = request.headers.get("Authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not hmac.compare_digest(str(supplied), str(token)):
            return jsonify({"ok": False, "error": "unauthorized"}), 401
        return None

    @app.errorhandler(413)
    def _too_large(_error):
        return jsonify({"ok": False, "error": "upload exceeds max_upload_mb"}), 413

    @app.errorhandler(404)
    def _not_found(_error):
        return jsonify({"ok": False, "error": "not found"}), 404

    @app.errorhandler(405)
    def _method_not_allowed(_error):
        return jsonify({"ok": False, "error": "method not allowed"}), 405

    def _resolve_path(value, label):
        if not value:
            raise ValueError(f"{label} is required")
        path = Path(value).resolve()
        root = cfg.get("input_root")
        if root:
            root_path = Path(root).resolve()
            try:
                common = os.path.commonpath([str(root_path), str(path)])
            except ValueError as exc:
                raise ValueError(f"{label} is outside input_root") from exc
            if Path(common) != root_path:
                raise ValueError(f"{label} is outside input_root")
        if not path.is_file():
            raise ValueError(f"{label} does not exist")
        return str(path)

    @app.get("/")
    def _index():
        return jsonify({
            "ok": True,
            "service": "cloud_review",
            "version": "1.0",
            "endpoints": [
                "GET /health",
                "POST /api/jobs",
                "GET /api/jobs",
                "GET /api/jobs/<id>",
                "GET /api/jobs/<id>/report",
                "GET /api/jobs/<id>/poses",
                "GET /api/jobs/<id>/overlay.mp4",
            ],
        })

    @app.get("/health")
    def _health():
        return jsonify(manager.health_info())

    @app.get("/api/jobs")
    def _list_jobs():
        return jsonify({"ok": True, "jobs": manager.list_jobs()})

    @app.post("/api/jobs")
    def _create_job():
        try:
            if request.is_json:
                data = request.get_json(silent=True) or {}
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                video_path = _resolve_path(data.get("video_path"), "video_path")
                analysis_path = _resolve_path(data.get("analysis_path"), "analysis_path") \
                    if data.get("analysis_path") else None
                online_path = _resolve_path(data.get("online_path"), "online_path") \
                    if data.get("online_path") else None
                stride = data.get("stride", cfg.get("default_stride", 2))
                stride = _parse_int(stride, "stride")
                max_frames = data.get("max_frames")
                if max_frames is not None:
                    max_frames = _parse_int(max_frames, "max_frames")
                render_overlay = _parse_bool(data.get("render_overlay"),
                                             cfg.get("default_render_overlay", False))
                swing_threshold = data.get("swing_threshold")
                if swing_threshold is not None:
                    swing_threshold = _parse_float(swing_threshold, "swing_threshold")
                job = manager.submit(
                    video_path, analysis_path=analysis_path, online_path=online_path,
                    stride=stride, max_frames=max_frames, render_overlay=render_overlay,
                    swing_threshold=swing_threshold)
                return jsonify({"ok": True, "job": job}), 202
            video_file = request.files.get("video")
            if video_file is None or not video_file.filename:
                raise ValueError("multipart field 'video' is required")
            suffix = Path(video_file.filename).suffix.lower()
            if suffix not in VIDEO_EXTENSIONS:
                raise ValueError(f"unsupported video extension: {suffix or '(none)'}")
            stride = _parse_int(request.form.get("stride", cfg.get("default_stride", 2)), "stride")
            max_frames_text = request.form.get("max_frames")
            max_frames = _parse_int(max_frames_text, "max_frames") if max_frames_text not in (None, "") else None
            render_overlay = _parse_bool(request.form.get("render_overlay"),
                                         cfg.get("default_render_overlay", False))
            swing_text = request.form.get("swing_threshold")
            swing_threshold = _parse_float(swing_text, "swing_threshold") if swing_text not in (None, "") else None
            job_id = manager.new_job_id()
            job_directory = manager.job_dir(job_id)
            job_directory.mkdir(parents=True, exist_ok=False)
            video_path = job_directory / ("input" + suffix)
            video_file.save(str(video_path))
            analysis_path = None
            analysis_file = request.files.get("analysis")
            if analysis_file is not None and analysis_file.filename:
                analysis_path = job_directory / "analysis.jsonl"
                analysis_file.save(str(analysis_path))
            online_path = None
            online_file = request.files.get("online")
            if online_file is not None and online_file.filename:
                online_path = job_directory / "online.jsonl"
                online_file.save(str(online_path))
            job = manager.submit(
                str(video_path), analysis_path=str(analysis_path) if analysis_path else None,
                online_path=str(online_path) if online_path else None,
                stride=stride, max_frames=max_frames, render_overlay=render_overlay,
                swing_threshold=swing_threshold, job_id=job_id, job_dir=job_directory)
            return jsonify({"ok": True, "job": job}), 202
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.get("/api/jobs/<job_id>")
    def _job_status(job_id):
        job = manager.snapshot(job_id)
        if job is None:
            return jsonify({"ok": False, "error": "job not found"}), 404
        return jsonify({"ok": True, "job": job})

    @app.get("/api/jobs/<job_id>/report")
    def _job_report(job_id):
        job = manager.snapshot(job_id)
        if job is None:
            return jsonify({"ok": False, "error": "job not found"}), 404
        if job["status"] != "done":
            return jsonify({"ok": False, "error": "job is not finished", "status": job["status"]}), 409
        report = manager.report(job_id)
        if report is None:
            return jsonify({"ok": False, "error": "report not found"}), 404
        return jsonify(report)

    @app.get("/api/jobs/<job_id>/poses")
    def _job_poses(job_id):
        path = manager.artifact_path(job_id, "poses.jsonl")
        if path is None:
            return jsonify({"ok": False, "error": "artifact not found"}), 404
        return send_file(str(path), mimetype="application/x-ndjson", as_attachment=True,
                         download_name="poses.jsonl")

    @app.get("/api/jobs/<job_id>/overlay.mp4")
    def _job_overlay(job_id):
        path = manager.artifact_path(job_id, "overlay.mp4")
        if path is None:
            return jsonify({"ok": False, "error": "artifact not found"}), 404
        return send_file(str(path), mimetype="video/mp4", as_attachment=False,
                         download_name="overlay.mp4")

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cloud post-match pose review service")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--storage", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--providers", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--decode-threads", type=int, default=None)
    parser.add_argument("--require-cuda", action="store_true", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--max-upload-mb", type=int, default=None)
    parser.add_argument("--default-stride", type=int, default=None)
    parser.add_argument("--swing-threshold", type=float, default=None)
    arguments = parser.parse_args(argv)
    config = build_config(arguments)
    app = create_app(config)
    print("cloud_review listening on http://%s:%s" % (config["host"], config["port"]), flush=True)
    app.run(host=config["host"], port=config["port"], threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
