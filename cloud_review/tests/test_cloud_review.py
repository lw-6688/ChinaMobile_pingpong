import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloud_review.geometry import table_homography
from cloud_review.kinematics import PlayerTracker, parse_person
from cloud_review.pipeline import analyze_video, load_sidecar
from cloud_review.pose import ModelUnavailable, PoseEstimator, normalize_providers
from cloud_review.server import create_app


def joints(cx, wrist_left=None, wrist_right=None, shoulder_width=40.0,
           shoulder_y=70.0, hip_y=140.0, ankle_y=210.0, confidence=0.9):
    points = np.zeros((17, 3), dtype=np.float64)
    for index in range(17):
        points[index] = [cx, shoulder_y, confidence]
    points[0] = [cx, shoulder_y - 20, 0.9]
    points[5] = [cx - shoulder_width / 2, shoulder_y, 0.9]
    points[6] = [cx + shoulder_width / 2, shoulder_y, 0.9]
    points[7] = [cx - shoulder_width / 2 - 8, shoulder_y + 35, 0.9]
    points[8] = [cx + shoulder_width / 2 + 8, shoulder_y + 35, 0.9]
    points[9] = [cx - shoulder_width / 2 - 10, shoulder_y + 65, 0.9]
    points[10] = [cx + shoulder_width / 2 + 10, shoulder_y + 65, 0.9]
    points[11] = [cx - 12, hip_y, 0.9]
    points[12] = [cx + 12, hip_y, 0.9]
    points[13] = [cx - 13, (hip_y + ankle_y) / 2, 0.9]
    points[14] = [cx + 13, (hip_y + ankle_y) / 2, 0.9]
    points[15] = [cx - 14, ankle_y, 0.9]
    points[16] = [cx + 14, ankle_y, 0.9]
    if wrist_left is not None:
        points[9] = [wrist_left[0], wrist_left[1], 0.9]
    if wrist_right is not None:
        points[10] = [wrist_right[0], wrist_right[1], 0.9]
    return points


def make_video(path, frames=12, fps=30, width=320, height=240):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("MJPG writer unavailable")
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    for _ in range(frames):
        writer.write(frame)
    writer.release()


class FakeEstimator:
    def __init__(self, frames=12, left_x=100.0, right_x=220.0):
        self.frames = frames
        self.left_x = left_x
        self.right_x = right_x
        self.calls = 0
        self.info = {
            "mode": "fake",
            "providers_used": {"fake": ["CUDAExecutionProvider"]},
            "warnings": [],
        }

    def detect(self, _rgb):
        index = min(self.calls, self.frames - 1)
        self.calls += 1
        offsets = [0, 0, 0, 2, 8, 30, 44, 46, 46, 46, 46, 46]
        offset = offsets[index] if index < len(offsets) else 46
        left = joints(self.left_x, wrist_left=(self.left_x - 30 + offset, 135))
        right = joints(self.right_x)
        return [
            {"score": 0.95, "bbox": [0, 0, 1, 1], "keypoints": left},
            {"score": 0.95, "bbox": [0, 0, 1, 1], "keypoints": right},
        ]


def prepare_case(directory):
    root = Path(directory)
    video = root / "clip.avi"
    make_video(video)
    analysis = root / "analysis.jsonl"
    analysis_rows = [
        {"t": "meta", "video_id": "cam0", "w": 320, "h": 240, "fps": 30, "angle": "0"},
        {"t": "table", "f": 0, "w": 320, "h": 240,
         "q": [[20, 40], [300, 40], [300, 200], [20, 200]]},
        {"t": "track", "f": 5, "x": 105, "y": 135, "c": 0.9},
    ]
    analysis.write_text("\n".join(json.dumps(row) for row in analysis_rows) + "\n",
                        encoding="utf-8")
    online = root / "online.jsonl"
    online_rows = [
        {"frame_id": 4, "x": 80, "y": 120, "video_id": "cam0"},
        {"frame_id": 8, "x": 240, "y": 120, "video_id": "cam0"},
    ]
    online.write_text("\n".join(json.dumps(row) for row in online_rows) + "\n",
                      encoding="utf-8")
    return video, analysis, online


class KinematicsTests(unittest.TestCase):
    def test_parse_person_features_and_filters(self):
        person = parse_person(joints(100), 0, 0.0, 320)
        self.assertIsNotNone(person)
        self.assertAlmostEqual(person["shoulder_width"], 40.0, places=3)
        self.assertAlmostEqual(person["features"]["stance"], 28.0 / 40.0, places=3)
        self.assertAlmostEqual(person["features"]["crouch"], 70.0 / 40.0, places=3)
        self.assertAlmostEqual(person["features"]["lean"], 0.0, places=3)
        self.assertGreater(person["features"]["knee_bend_deg"], 150.0)
        low_score = joints(100)
        low_score[[5, 6], 2] = 0.1
        self.assertIsNone(parse_person(low_score, 0, 0.0, 320))
        narrow = joints(100, shoulder_width=2.0)
        self.assertIsNone(parse_person(narrow, 0, 0.0, 320))

    def test_tracker_selects_sides_and_measures_image_movement(self):
        tracker = PlayerTracker(fps=30, width=320, height=240, matrix=None)
        for index, frame in enumerate((0, 2, 4)):
            people = [
                parse_person(joints(100 + index * 6), frame, frame / 30.0, 320),
                parse_person(joints(220), frame, frame / 30.0, 320),
            ]
            tracker.update(frame, people)
        result = tracker.finalize()
        self.assertTrue(result["players"]["left"]["present"])
        self.assertTrue(result["players"]["right"]["present"])
        left = result["players"]["left"]
        self.assertEqual(left["movement"]["space"], "image")
        self.assertGreater(left["movement"]["distance_sw"], 0.0)
        self.assertLess(result["players"]["right"]["movement"]["distance_sw"], 0.1)
        self.assertEqual(sum(sum(row) for row in left["movement"]["heatmap"]["counts"]), 3)

    def test_tracker_projects_table_space_and_swing_events(self):
        matrix = table_homography([(20, 40), (300, 40), (300, 200), (20, 200)])
        tracker = PlayerTracker(fps=30, width=320, height=240, matrix=matrix,
                                swing_threshold=5.0)
        offsets = [0, 0, 0, 2, 8, 30, 44, 46, 46, 46, 46, 46]
        for index, offset in enumerate(offsets):
            people = [
                parse_person(joints(100 + (index % 3) * 4, wrist_left=(70 + offset, 135)),
                             index, index / 30.0, 320),
                parse_person(joints(220), index, index / 30.0, 320),
            ]
            tracker.update(index, people)
        result = tracker.finalize(ball_points=[(5, 105, 135)])
        left = result["players"]["left"]
        self.assertTrue(left["present"])
        self.assertEqual(left["movement"]["space"], "table")
        self.assertGreater(left["movement"]["distance_m"], 0.0)
        self.assertEqual(len(result["swings"]), 1)
        event = result["swings"][0]
        self.assertEqual(event["side"], "left")
        self.assertEqual(event["arm"], "left")
        self.assertEqual(event["f"], 5)
        self.assertTrue(event["near_ball"])
        self.assertLess(event["ball_distance_sw"], 1.0)
        self.assertAlmostEqual(left["posture"]["stance"], 28.0 / 40.0, places=2)


class SidecarAndPipelineTests(unittest.TestCase):
    def test_sidecar_parsing_ignores_invalid_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis = root / "analysis.jsonl"
            analysis.write_text(
                json.dumps({"t": "meta", "w": 320, "h": 240, "fps": 30, "angle": "90"}) + "\n"
                + json.dumps({"t": "table", "q": [[1, 2], [3, 4]]}) + "\n"
                + json.dumps({"t": "table", "w": 320, "h": 240,
                              "q": [[20, 40], [300, 40], [300, 200], [20, 200]]}) + "\n"
                + "not-json\n"
                + json.dumps({"t": "track", "f": 3, "x": 10, "y": 20, "c": 0.8}) + "\n",
                encoding="utf-8")
            online = root / "online.jsonl"
            online.write_text(json.dumps({"frame_id": 5, "x": 10, "y": 20}) + "\n",
                              encoding="utf-8")
            loaded = load_sidecar(analysis, online, 320, 240)
            self.assertEqual(loaded["meta"]["angle"], "90")
            self.assertIsNotNone(loaded["quad"])
            self.assertEqual(loaded["ball_points"], [(3, 10.0, 20.0)])
            self.assertEqual(loaded["landings"], [(5, 10.0, 20.0)])
            self.assertGreaterEqual(loaded["errors"], 2)

    def test_analyze_video_report_poses_and_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, analysis, online = prepare_case(root)
            output = root / "out"
            stages = []
            estimator = FakeEstimator()
            report = analyze_video(
                video, output, estimator, analysis_path=analysis, online_path=online,
                stride=1, swing_threshold=5.0, render_overlay=True,
                progress=lambda stage, processed, total: stages.append((stage, processed, total)))
            self.assertTrue(report["ok"])
            self.assertEqual(report["video"]["frames_read"], 12)
            self.assertEqual(report["video"]["pose_frames"], 12)
            self.assertTrue(report["source"]["table_ready"])
            self.assertTrue(report["players"]["left"]["present"])
            self.assertTrue(report["players"]["right"]["present"])
            self.assertEqual(report["players"]["left"]["movement"]["space"], "table")
            self.assertEqual(len(report["swings"]), 1)
            self.assertTrue(report["swings"][0]["near_ball"])
            self.assertEqual(report["landings"]["count"], 2)
            self.assertEqual(report["landings"]["left"], 1)
            self.assertEqual(report["landings"]["right"], 1)
            self.assertIn("overlay", report["artifacts"])
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "overlay.mp4").is_file())
            lines = (output / "poses.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 13)
            self.assertEqual(json.loads(lines[0])["t"], "meta")
            self.assertEqual(json.loads(lines[1])["t"], "pose")
            self.assertIn(("done", 12, 12), stages)

    def test_max_frames_truncates_and_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, analysis, online = prepare_case(root)
            report = analyze_video(
                video, root / "out", FakeEstimator(), analysis_path=analysis,
                online_path=online, stride=2, max_frames=5)
            self.assertEqual(report["video"]["frames_read"], 5)
            self.assertEqual(report["video"]["pose_frames"], 3)
            self.assertTrue(any("max_frames" in item for item in report["warnings"]))


class PoseEstimatorTests(unittest.TestCase):
    def test_split_model_cpu_inference(self):
        split = ROOT / "submission" / "joint" / "orin" / "pose-split"
        if not (split / "pose-conv.onnx").is_file():
            self.skipTest("split pose model not present")
        estimator = PoseEstimator(split_dir=split, providers=["CPUExecutionProvider"])
        self.assertEqual(estimator.info["mode"], "split")
        self.assertIn("CPUExecutionProvider", estimator.info["providers_used"]["pose-conv"])
        detections = estimator.detect(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertIsInstance(detections, list)

    def test_explicit_missing_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable):
                PoseEstimator(model=Path(tmp) / "missing.onnx", search_root=tmp)

    def test_require_cuda_rejects_cpu_only_runtime(self):
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            self.skipTest("CUDA provider is available")
        with self.assertRaises(ModelUnavailable):
            normalize_providers("auto", require_cuda=True)


class ServerTests(unittest.TestCase):
    def _wait_done(self, client, job_id, timeout=10.0, headers=None):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            response = client.get("/api/jobs/" + job_id, headers=headers)
            self.assertEqual(response.status_code, 200)
            last = response.get_json()["job"]
            if last["status"] in ("done", "error"):
                return last
            time.sleep(0.02)
        self.fail(f"job did not finish: {last}")

    def test_json_path_job_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, analysis, online = prepare_case(root)
            app = create_app(
                {"storage_dir": str(root / "storage"), "input_root": str(root),
                 "default_stride": 1, "token": None},
                estimator_factory=lambda: FakeEstimator())
            manager = app.extensions["cloud_review"]["manager"]
            try:
                client = app.test_client()
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.get_json()["service"], "cloud_review")
                response = client.post("/api/jobs", json={
                    "video_path": str(video),
                    "analysis_path": str(analysis),
                    "online_path": str(online),
                    "stride": 1,
                })
                self.assertEqual(response.status_code, 202)
                job_id = response.get_json()["job"]["id"]
                job = self._wait_done(client, job_id)
                self.assertEqual(job["status"], "done", job.get("error"))
                self.assertEqual(job["stage"], "done")
                self.assertEqual(job["percent"], 100)
                report = client.get(f"/api/jobs/{job_id}/report")
                self.assertEqual(report.status_code, 200)
                payload = report.get_json()
                report.close()
                self.assertEqual(len(payload["swings"]), 1)
                self.assertEqual(payload["landings"]["count"], 2)
                poses = client.get(f"/api/jobs/{job_id}/poses")
                self.assertEqual(poses.status_code, 200)
                self.assertIn(b'"t":"meta"', poses.data)
                poses.close()
                missing = client.get("/api/jobs/nope")
                self.assertEqual(missing.status_code, 404)
            finally:
                manager.close()

    def test_upload_job_and_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, analysis, online = prepare_case(root)
            app = create_app(
                {"storage_dir": str(root / "storage"), "default_stride": 1,
                 "token": "secret", "input_root": str(root / "allowed")},
                estimator_factory=lambda: FakeEstimator())
            manager = app.extensions["cloud_review"]["manager"]
            try:
                client = app.test_client()
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/api/jobs").status_code, 401)
                headers = {"X-API-Key": "secret"}
                video_bytes = video.read_bytes()
                analysis_bytes = analysis.read_bytes()
                online_bytes = online.read_bytes()
                response = client.post(
                    "/api/jobs", headers=headers,
                    data={
                        "video": (io.BytesIO(video_bytes), "clip.avi"),
                        "analysis": (io.BytesIO(analysis_bytes), "analysis.jsonl"),
                        "online": (io.BytesIO(online_bytes), "online.jsonl"),
                        "stride": "1",
                    },
                    content_type="multipart/form-data")
                self.assertEqual(response.status_code, 202)
                job_id = response.get_json()["job"]["id"]
                job = self._wait_done(client, job_id, headers=headers)
                self.assertEqual(job["status"], "done", job.get("error"))
                report = client.get(f"/api/jobs/{job_id}/report", headers=headers)
                self.assertEqual(report.status_code, 200)
                self.assertEqual(report.get_json()["landings"]["count"], 2)
                report.close()
                bad = client.post("/api/jobs", headers=headers, json={
                    "video_path": str(root / "missing.avi")})
                self.assertEqual(bad.status_code, 400)
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
