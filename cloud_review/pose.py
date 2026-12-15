"""ONNX Runtime wrapper for RTMO-S full or convolution/decoder split models."""

import os
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:  # pragma: no cover - reported at runtime
    ort = None
    _ORT_IMPORT_ERROR = exc

POSE_SIZE = 640
DET_THRESHOLD = 0.45
DEFAULT_REPO_SPLIT = ("submission", "joint", "orin", "pose-split")
MODEL_FILENAMES = ("rtmo-s.onnx", "rtmo_s.onnx", "end2end.onnx")


class ModelUnavailable(RuntimeError):
    """Raised when no usable RTMO-S model file can be found."""


def repo_root():
    return Path(__file__).resolve().parents[1]


def _has_split(folder):
    folder = Path(folder)
    return all((folder / name).is_file() for name in ("pose-conv.onnx", "pose-decode.onnx"))


def resolve_model(model=None, split_dir=None, search_root=None):
    """Return {"mode": "full"|"split", "path"|..., "source": ...}."""
    if ort is None:
        raise ModelUnavailable(f"onnxruntime is not installed: {_ORT_IMPORT_ERROR}")
    root = Path(search_root) if search_root else repo_root()
    explicit = []
    for value, label in ((model, "model"), (split_dir, "split_dir"),
                         (os.environ.get("RTMO_MODEL"), "RTMO_MODEL"),
                         (os.environ.get("RTMO_SPLIT_DIR"), "RTMO_SPLIT_DIR")):
        if value:
            explicit.append((Path(value), label))
    for candidate, label in explicit:
        if candidate.is_file() and candidate.suffix.lower() == ".onnx":
            return {"mode": "full", "path": candidate, "source": label}
        if candidate.is_dir() and _has_split(candidate):
            return {"mode": "split", "path": candidate, "source": label}
        raise ModelUnavailable(f"{label} does not point to an RTMO-S ONNX or split directory: {candidate}")
    candidates = []
    for name in MODEL_FILENAMES:
        candidates.append(root / name)
        candidates.append(root / "cloud_review" / name)
        candidates.append(root / "cloud_review" / "models" / name)
    candidates.append(root.joinpath(*DEFAULT_REPO_SPLIT))
    checked = []
    for candidate in candidates:
        checked.append(str(candidate))
        if candidate.is_file() and candidate.suffix.lower() == ".onnx":
            return {"mode": "full", "path": candidate, "source": "auto"}
        if candidate.is_dir() and _has_split(candidate):
            return {"mode": "split", "path": candidate, "source": "auto"}
    raise ModelUnavailable("No RTMO-S model found. Checked: " + ", ".join(checked))


def _provider_names(providers):
    return [item[0] if isinstance(item, (tuple, list)) else item for item in providers]


def normalize_providers(requested=None, require_cuda=False):
    if ort is None:
        raise ModelUnavailable(f"onnxruntime is not installed: {_ORT_IMPORT_ERROR}")
    available = ort.get_available_providers()
    if requested is None:
        requested = os.environ.get("RTMO_PROVIDERS") or os.environ.get("CLOUD_PROVIDERS") or "auto"
    if isinstance(requested, str):
        text = requested.strip()
        names = [] if text.lower() == "auto" else [part.strip() for part in text.split(",") if part.strip()]
    else:
        names = [str(item) for item in requested]
    warnings = []
    if not names:
        if "CUDAExecutionProvider" in available:
            names = ["CUDAExecutionProvider"]
        elif "TensorrtExecutionProvider" in available:
            names = ["TensorrtExecutionProvider"]
        else:
            names = ["CPUExecutionProvider"]
    selected = []
    for name in names:
        if name in available:
            if name not in selected:
                selected.append(name)
        else:
            warnings.append(f"requested provider {name} is unavailable; available={available}")
    if require_cuda and "CUDAExecutionProvider" not in selected:
        raise ModelUnavailable(
            "CUDAExecutionProvider is required but unavailable. "
            f"onnxruntime providers={available}; install onnxruntime-gpu with a CUDA-compatible build.")
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    specs = []
    for name in selected:
        if name == "CUDAExecutionProvider":
            device = os.environ.get("RTMO_CUDA_DEVICE", "0")
            try:
                device_id = int(device)
            except ValueError:
                device_id = 0
            specs.append(("CUDAExecutionProvider", {"device_id": device_id}))
        else:
            specs.append(name)
    return specs, warnings


class PoseEstimator:
    """Run RTMO-S on RGB frames and return COCO-17 keypoints in source pixels."""

    def __init__(self, model=None, split_dir=None, providers=None, threads=0,
                 decode_threads=1, require_cuda=False, search_root=None):
        if ort is None:
            raise ModelUnavailable(f"onnxruntime is not installed: {_ORT_IMPORT_ERROR}")
        source = resolve_model(model=model, split_dir=split_dir, search_root=search_root)
        self.source = source
        self.warnings = []
        specs, warnings = normalize_providers(providers, require_cuda=require_cuda)
        self.warnings.extend(warnings)
        self.requested_providers = _provider_names(specs)
        self.require_cuda = require_cuda
        if source["mode"] == "full":
            self.session, used = self._make_session(source["path"], specs, threads, "full")
            self.providers_used = {"full": used}
            self._check_cuda(used)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [item.name for item in self.session.get_outputs()]
            self._dets_index = self._find_output(self.output_names, "dets", 0)
            self._kps_index = self._find_output(self.output_names, "keypoints", 1)
        else:
            conv_path = Path(source["path"]) / "pose-conv.onnx"
            decode_path = Path(source["path"]) / "pose-decode.onnx"
            self.conv, used_conv = self._make_session(conv_path, specs, threads, "pose-conv")
            decode_specs = [item for item in specs if _provider_names([item])[0] != "CUDAExecutionProvider"]
            decode_specs = decode_specs or ["CPUExecutionProvider"]
            try:
                self.decode, used_decode = self._make_session(
                    decode_path, decode_specs, decode_threads, "pose-decode")
            except Exception as exc:
                self.warnings.append(f"pose-decode failed on {decode_specs}: {exc}")
                self.decode, used_decode = self._make_session(
                    decode_path, ["CPUExecutionProvider"], decode_threads, "pose-decode")
            self.providers_used = {"pose-conv": used_conv, "pose-decode": used_decode}
            self._check_cuda([used_conv])
            self.conv_input = self.conv.get_inputs()[0].name
            self.conv_outputs = [item.name for item in self.conv.get_outputs()]
            self.decode_inputs = [item.name for item in self.decode.get_inputs()]
            self.decode_outputs = [item.name for item in self.decode.get_outputs()]
            self._dets_index = self._find_output(self.decode_outputs, "dets", 0)
            self._kps_index = self._find_output(self.decode_outputs, "keypoints", 1)
        self._blank = np.full((1, 3, POSE_SIZE, POSE_SIZE), 114.0, dtype=np.float32)
        self._run(self._blank)

    def _check_cuda(self, used):
        names = _provider_names(used) if used else []
        if self.require_cuda and "CUDAExecutionProvider" not in names:
            raise ModelUnavailable(
                "CUDAExecutionProvider was requested but the session fell back to "
                f"{names}. Check the onnxruntime-gpu build and CUDA/cuDNN libraries.")

    @staticmethod
    def _find_output(names, wanted, fallback):
        if wanted in names:
            return names.index(wanted)
        for index, name in enumerate(names):
            if wanted in name.lower():
                return index
        return fallback

    def _make_session(self, path, providers, threads, label):
        if ort is None:
            raise ModelUnavailable(f"onnxruntime is not installed: {_ORT_IMPORT_ERROR}")
        options = ort.SessionOptions()
        if threads and int(threads) > 0:
            options.intra_op_num_threads = int(threads)
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        except Exception as exc:
            if _provider_names(providers) == ["CPUExecutionProvider"]:
                raise
            self.warnings.append(f"{label} failed with requested providers: {exc}; falling back to CPU")
            session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        return session, session.get_providers()

    @property
    def info(self):
        names = self.source["path"]
        return {
            "mode": self.source["mode"],
            "path": str(names),
            "providers_requested": list(self.requested_providers),
            "providers_used": {key: list(value) for key, value in self.providers_used.items()},
            "input_size": POSE_SIZE,
            "warnings": list(self.warnings),
        }

    def _run(self, tensor):
        if self.source["mode"] == "full":
            outputs = self.session.run(None, {self.input_name: tensor})
            return [outputs[self._dets_index], outputs[self._kps_index]]
        features = self.conv.run(self.conv_outputs, {self.conv_input: tensor})
        mapping = dict(zip(self.conv_outputs, features))
        inputs = {}
        for name in self.decode_inputs:
            if name not in mapping:
                raise ValueError(f"pose decoder input {name} missing from convolution outputs")
            inputs[name] = mapping[name]
        outputs = self.decode.run(None, inputs)
        return [outputs[self._dets_index], outputs[self._kps_index]]

    def _preprocess(self, rgb):
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError("Pose input must be HxWx3 RGB")
        if image.shape[2] > 3:
            image = image[..., :3]
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Pose input is empty")
        ratio = min(1.0, POSE_SIZE / max(height, width))
        resized_width = max(1, int(width * ratio))
        resized_height = max(1, int(height * ratio))
        if resized_width != width or resized_height != height:
            resized = cv2.resize(image, (resized_width, resized_height))
        else:
            resized = image
        tensor = np.full((1, 3, POSE_SIZE, POSE_SIZE), 114.0, dtype=np.float32)
        tensor[0, :, :resized_height, :resized_width] = resized[..., ::-1].transpose(2, 0, 1)
        return tensor, resized_width, resized_height, width, height

    def detect(self, rgb):
        """Return detections: {"score", "bbox", "keypoints" (17x3 ndarray)}."""
        tensor, rw, rh, width, height = self._preprocess(rgb)
        dets, keypoints = self._run(tensor)
        dets = np.asarray(dets, dtype=np.float32)
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if dets.ndim == 3:
            dets = dets[0]
        if keypoints.ndim == 4:
            keypoints = keypoints[0]
        if dets.ndim == 1:
            if dets.size == 0:
                dets = dets.reshape(0, 5)
            elif dets.size % 5 == 0:
                dets = dets.reshape(-1, 5)
            else:
                dets = dets.reshape(1, -1)
        if keypoints.ndim == 2:
            if keypoints.size == 0:
                keypoints = keypoints.reshape(0, 17, 3)
            elif keypoints.size % 51 == 0:
                keypoints = keypoints.reshape(-1, 17, 3)
        if dets.ndim != 2 or dets.shape[1] < 5:
            raise ValueError(f"Unexpected RTMO-S detections shape: {dets.shape}")
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            raise ValueError(f"Unexpected RTMO-S keypoints shape: {keypoints.shape}")
        scale_x, scale_y = width / float(rw), height / float(rh)
        results = []
        count = min(len(dets), len(keypoints))
        for index in range(count):
            score = float(dets[index, 4])
            if not np.isfinite(score) or score < DET_THRESHOLD:
                continue
            joints = keypoints[index].astype(np.float64, copy=True)
            if not np.isfinite(joints).all():
                continue
            joints[:, 0] *= scale_x
            joints[:, 1] *= scale_y
            box = dets[index, :4].astype(np.float64, copy=True)
            box[[0, 2]] *= scale_x
            box[[1, 3]] *= scale_y
            results.append({
                "score": round(score, 4),
                "bbox": [round(float(value), 1) for value in box],
                "keypoints": joints,
            })
        return results
