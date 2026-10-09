set -euo pipefail
mkdir -p /participant/codex_pp_buffered/weights
cp -a /participant/codex_pp/weights/ball.onnx /participant/codex_pp_buffered/weights/ball.onnx
CODEX_SOLUTION=codex_pp_buffered.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
