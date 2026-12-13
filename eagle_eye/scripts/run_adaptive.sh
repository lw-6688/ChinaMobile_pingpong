#!/usr/bin/env bash
# Support both the repository layout and existing flat board deployments.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
replay="$here/../src/replay.py"
if [[ ! -f "$replay" ]]; then
    replay="$here/replay.py"
fi
cd "${EAGLE_BOARD_DIR:-$HOME/board-tests/net-review-84dca69}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:$HOME/china-mobile-pingpong/python_deps:${PYTHONPATH:-}"

lock=0
if [[ ${1:-} == --maxn ]]; then
    lock=1
    shift
fi
mode=(--save-track)
case ${1:-public} in
    public) source_args=(--manifest public-data/manifest.json) ;;
    nano) source_args=(--frames 240) ;;
    online-public) source_args=(--manifest public-data/manifest.json) ;;
    online-nano) source_args=(--frames 240) ;;
    online-extra) source_args=(--clip-offset 240 --frames 560) ;;
    online-validation) source_args=(--clip-offset -700 --frames 420) ;;
    online-camera) source_args=(--camera-index "${CAMERA_INDEX:-4}" --size "${CAMERA_SIZE:-720p}" --angles "${ANGLE:-90}" --frames "${FRAMES:-900}" --camera-buffers "${CAMERA_BUFFERS:-2}") ;;
    *) echo "Usage: bash run_adaptive.sh [--maxn] [public|nano|online-public|online-nano|online-extra|online-validation|online-camera] [continuity|balanced]" >&2; exit 2 ;;
esac
if [[ ${1:-} == online-* ]]; then
    mode=(--online only --adaptive-delay --read-depth 1)
    if [[ ${SAVE_TRACK:-0} == 1 ]]; then
        mode+=(--save-track)
    fi
    if [[ ${VISUAL_REVIEW:-0} == 1 ]]; then
        mode+=(--visual-review)
    fi
fi
views=${2:-continuity}
[[ $views == continuity || $views == balanced ]] || exit 2
out=$(mktemp -d "$PWD/adaptive-${1:-public}.XXXXXXXX")
echo "Run directory: $out"
irq_path=
prior=
restore() {
    local status=$?
    if [[ -n $irq_path ]]; then
        echo "$irq_before" | sudo tee "$irq_path" >/dev/null || status=1
        echo "Restored USB affinity: $(cat "$irq_path")"
    fi
    if [[ -n $prior ]]; then
        if [[ -s "$out/clocks" ]]; then
            sudo jetson_clocks --restore "$out/clocks" || status=1
        fi
        sudo nvpmodel -m "$prior" || status=1
        sudo nvpmodel -q || status=1
    fi
    exit "$status"
}
trap restore EXIT
if ((lock)); then
    sudo nvpmodel -q > "$out/previous-mode"
    saved=$(tail -1 "$out/previous-mode")
    [[ $saved =~ ^[0-9]+$ ]] || exit 1
    prior=$saved
    sudo nvpmodel -m 0
    sudo jetson_clocks --store "$out/clocks"
    sudo jetson_clocks
fi
if [[ ${1:-} == online-camera && -n ${USB_IRQ_CPU:-} ]]; then
    # On this Orin NX, USB 2 and USB 3 share the Tegra xHCI interrupt.
    irq=$(awk '/xhci-hcd:usb1$/ {sub(":","",$1);print $1}' /proc/interrupts)
    [[ $irq =~ ^[0-9]+$ && $USB_IRQ_CPU =~ ^[0-9]+$ ]] || exit 2
    [[ $(cat "/sys/devices/system/cpu/cpu$USB_IRQ_CPU/online") == 1 ]] || exit 2
    irq_before=$(cat "/proc/irq/$irq/smp_affinity_list")
    irq_path="/proc/irq/$irq/smp_affinity_list"
    printf 'irq=%s before=%s requested=%s\n' "$irq" "$irq_before" "$USB_IRQ_CPU" | tee "$out/usb-irq"
    echo "$USB_IRQ_CPU" | sudo tee "$irq_path" >/dev/null
    [[ $(cat "/proc/irq/$irq/effective_affinity_list") == "$USB_IRQ_CPU" ]] || exit 1
fi
python3 "$replay" three-stage --pose-threads 6 --queue-depth 4 \
    --cuda-graph --prepare-ahead --ball-input 512x288 "${mode[@]}" \
    --input-transform "${INPUT_TRANSFORM:-raw}" --views "$views" --early-retry "${source_args[@]}" --output "$out/results"
