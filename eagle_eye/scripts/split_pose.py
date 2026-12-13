"""Split RTMO-S before dynamic selection. Run on a host with ONNX and ONNX Runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def split(source, out):
    model = onnx.load(source)
    image, = model.graph.input
    image.type.tensor_type.shape.dim[0].dim_value = 1
    outputs = [v.name for v in model.graph.output]
    if outputs != ["dets", "keypoints"]:
        raise ValueError("Expected RTMO-S boxes and keypoints")
    nodes = model.graph.node
    cut = max(i for i, node in enumerate(nodes) if node.op_type == "Conv") + 1
    needed = {name for node in nodes[cut:] for name in node.input}
    features = [name for node in nodes[:cut] if node.op_type != "Constant"
                for name in node.output if name in needed]
    if len(features) != 8:
        raise ValueError(f"Unexpected RTMO-S convolution outputs: {features}")
    model = onnx.shape_inference.infer_shapes(model)
    trunk = onnx.utils.Extractor(model).extract_model([image.name], features)
    # The original graph has symbolic spatial dimensions after its resize layers.
    # Resolve them from one real forward pass before exporting the decoder.
    sample = np.random.default_rng(42).integers(0, 256, (1, 3, 640, 640)).astype(np.float32)
    def session(graph):
        return ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    values = session(trunk).run(None, {image.name: sample})
    for value, array in zip(trunk.graph.output, values):
        value.CopyFrom(onnx.helper.make_tensor_value_info(value.name, onnx.TensorProto.FLOAT, array.shape))
    decoder = onnx.utils.Extractor(model).extract_model(features, outputs)
    for value, ref in zip(decoder.graph.input, trunk.graph.output):
        if value.name != ref.name:
            raise ValueError("Feature order changed")
        value.CopyFrom(ref)
    for graph in (trunk, decoder):
        onnx.checker.check_model(graph)
    decoded = session(decoder).run(None, dict(zip(features, values)))
    reference = session(model).run(None, {image.name: sample})
    for actual, expected in zip(decoded, reference):
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(trunk, out / "pose-conv.onnx")
    onnx.save(decoder, out / "pose-decode.onnx")
    report = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "features": {k: list(v.shape) for k, v in zip(features, values)},
              "conv_nodes": len(trunk.graph.node), "decode_nodes": len(decoder.graph.node)}
    (out / "pose-split.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    split(args.source, args.out)
