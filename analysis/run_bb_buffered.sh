set -euo pipefail
cp -a /participant/codex_bb/weights/clf.onnx /participant/codex_bb/gate_buffered/weights/clf.onnx
cp -a /participant/codex_bb/reference/weights/player.onnx /participant/codex_bb/gate_buffered/weights/player.onnx
CODEX_BB_VARIANT=gate_buffered bash /participant/codex_bb/run_bb_eval.sh
