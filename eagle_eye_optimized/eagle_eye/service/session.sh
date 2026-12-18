#!/usr/bin/env bash
# One local session. Only the offline acceptance command supplies --inject-rally.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
board=${EAGLE_BOARD_DIR:-$repo}
deps=${EAGLE_DEPS:-$repo/participant/pingpang}
: "${SESSION_DIR:?SESSION_DIR must be set}"
: "${SESSION_FRAMES:?SESSION_FRAMES must be set}"

export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$board:$deps:${PYTHONPATH:-}"
export EAGLE_BOARD_DIR="$board"
export INPUT_TRANSFORM="${INPUT_TRANSFORM:-auto}"
export STREAM_THREAD_CPUS="${STREAM_THREAD_CPUS:-5,6,7}"

if [[ -n ${STREAM_RTMP:-} && -z ${LD_PRELOAD:-} && -e /lib/aarch64-linux-gnu/libGLdispatch.so.0 ]]; then
    export LD_PRELOAD=/lib/aarch64-linux-gnu/libGLdispatch.so.0
fi

pose_args=()
analysis_args=()
test_args=()
if [[ ${1:-} == --inject-rally ]]; then
    test_args=(--inject-rally --rally-repeats "${EAGLE_REPEATS:-1}")
fi
if [[ -n ${POSE_DIR:-} ]]; then
    pose_args=(--pose-dir "$POSE_DIR")
fi
if [[ ${EAGLE_ANALYSIS:-0} == 1 ]]; then
    analysis_args=(--analysis --analysis-pose-every "${EAGLE_ANALYSIS_POSE_EVERY:-15}" \
        --analysis-topdown-every "${EAGLE_ANALYSIS_TOPDOWN_EVERY:-4}")
fi

if [[ -n ${CAMERA_DEVICE:-} ]]; then
    device=$(readlink -e "$CAMERA_DEVICE")
    [[ "$device" =~ ^/dev/video[0-9]+$ ]] || exit 2
    CAMERA_INDEX=${device#/dev/video}
fi
cd "$board"
exec python3 "$repo/eagle_eye/src/replay.py" three-stage \
    --queue-depth 4 --prepare-ahead \
    --ball-input 512x288 --input-transform "$INPUT_TRANSFORM" \
    --views cached --early-retry --online only --adaptive-delay \
    --read-depth "${EAGLE_READ_DEPTH:-8}" --visual-review --refresh-surface \
    --camera-index "${CAMERA_INDEX:-4}" --size 1080p --angles "${ANGLE:-0}" \
    --camera-buffers 6 --frames "$SESSION_FRAMES" \
    --stream-rtmp "${STREAM_RTMP:-}" --stream-size "${STREAM_SIZE:-540p}" \
    --stream-bitrate "${STREAM_BITRATE:-1500000}" \
    "${pose_args[@]}" "${analysis_args[@]}" "${test_args[@]}" \
    --output "$SESSION_DIR/results" >> "$SESSION_DIR/worker.log" 2>&1
