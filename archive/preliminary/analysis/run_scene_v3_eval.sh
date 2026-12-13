set -euo pipefail
mkdir -p /participant/codex_bb/gate_scene_v3
cp -a /participant/codex_bb/gate_buffered/. /participant/codex_bb/gate_scene_v3/
cp -a /participant/codex_bb/train_scene_v3/scene_v3.onnx /participant/codex_bb/gate_scene_v3/weights/clf.onnx
CODEX_BB_VARIANT=gate_scene_v3 CODEX_BB_DECODER=gpu bash /participant/codex_bb/run_bb_eval.sh
