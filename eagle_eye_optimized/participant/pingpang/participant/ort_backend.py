"""Portable ONNX runner. CPU use is explicit; a requested GPU must be present."""
import numpy as np
import onnxruntime as ort

# Keep model execution local, including on machines with telemetry enabled.
ort.disable_telemetry_events()

def session(path, backend):
    if not path.is_file():
        raise FileNotFoundError(f"Missing model: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    provider = {'cpu':'CPUExecutionProvider','cuda':'CUDAExecutionProvider'}[backend]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f'{provider} unavailable')
    model = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
    if model.get_providers()[0] != provider:
        raise RuntimeError(f'{provider} initialization failed')
    return model

class Forward:
    def __init__(self, path, backend):
        self.model = session(path, backend)
        self.name = self.model.get_inputs()[0].name
        self.input_array = np.empty((1,9,288,512), np.float32)

    def __call__(self, array):
        return self.model.run(None, {self.name: array})[0]
