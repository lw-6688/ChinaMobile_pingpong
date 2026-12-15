#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
PY=/opt/conda/envs/conda_env/bin/python3
[[ -x "$PY" ]] || PY=python3
mode=${1:-verify}
case "$mode" in
  verify|platform|docker) ;;
  *) echo "Usage: bash captain.sh verify | platform DATA | docker DATA [sport-base_v1.tar]" >&2; exit 2 ;;
esac
chmod +x participant/run_all.sh participant/{pingpang,basketball}/run.sh
"$PY" checks/verify_joint.py participant checks/SHA256SUMS
for t in pingpang basketball; do
  "$PY" "participant/$t/integrity.py" --verify
done
if [[ "$mode" == verify ]]; then echo "PACKAGE OK"; exit 0; fi
[[ -n ${2:-} ]] || { echo "Specify the unpacked official participant directory or input directory." >&2; exit 2; }
data=$(cd -- "$2" && pwd -P)
resolve_data() {
  local t=$1 base
  for base in "$data/$t/public_data" "$data/$t" "$data/participant/$t/public_data"; do
    if [[ -f "$base/manifest.json" && -d "$base/videos" ]]; then
      (cd -- "$base" && pwd -P)
      return
    fi
  done
  echo "Missing official $t public_data in $data" >&2
  return 1
}
pp=$(resolve_data pingpang)
bb=$(resolve_data basketball)
work=$(mktemp -d "$root/check-run.XXXXXX")
mkdir "$work/output"
echo "Logs and output: $work"
env_check='set -e
PY=/opt/conda/envs/conda_env/bin/python3
test -x "$PY" || PY=python3
export LD_LIBRARY_PATH="/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -c "import torch, scipy, onnx; assert torch.cuda.device_count()==2, torch.cuda.device_count()"
for t in pingpang basketball; do
  "$PY" /participant/$t/scripts/check_env.py
done'
if [[ "$mode" == platform ]]; then
  if [[ -L /participant || ( -e /participant && ! -d /participant ) ]]; then
    echo "Unexpected /participant. Use a clean instance." >&2; exit 1
  fi
  if [[ ! -e /participant ]]; then
    cp -a -- participant /participant
  elif [[ -z "$(ls -A /participant)" ]]; then
    cp -a -- participant/. /participant/
  else
    echo "Existing /participant will only be verified, never overwritten."
  fi
  "$PY" checks/verify_joint.py /participant checks/SHA256SUMS
  mkdir "$work/input"
  ln -s "$pp" "$work/input/pingpang"
  ln -s "$bb" "$work/input/basketball"
  bash -c "$env_check" 2>&1 | tee "$work/env.log"
  unset SOLUTION DECODER TIMEOUT_SEC
  /participant/run_all.sh "$work/input" "$work/output" </dev/null 2>&1 | tee "$work/run.log"
  "$PY" checks/verify_joint.py /participant checks/SHA256SUMS
else
  if [[ -n ${3:-} ]]; then docker load -i "$3"; fi
  docker image inspect sport-base:v1 >/dev/null || { echo "Load official sport-base_v1.tar first." >&2; exit 1; }
  tag="sport-vision-submit:wukong-v3-r11-${work##*.}"
  tag=${tag,,}
  docker build --pull=false --network=none -t "$tag" .
  image_id=$(docker image inspect --format '{{.Id}}' "$tag")
  [[ $(docker image inspect --format '{{json .Config.Entrypoint}}' "$image_id") == '["/participant/run_all.sh"]' ]]
  gpu=(--rm --network none --gpus '"device=0,1"')
  docker run "${gpu[@]}" --entrypoint bash "$image_id" -c "$env_check" 2>&1 | tee "$work/env.log"
  docker run "${gpu[@]}" \
    -v "$pp:/participant/input/pingpang:ro" -v "$bb:/participant/input/basketball:ro" \
    -v "$work/output:/participant/output" "$image_id" </dev/null 2>&1 | tee "$work/run.log"
fi
"$PY" checks/check_output.py "$work/output"
if [[ "$mode" == docker ]]; then
  [[ "$(docker image inspect --format '{{.Id}}' "$tag")" == "$image_id" ]]
  (cd "$work" && docker save -o sport-vision-submit.tar "$tag" &&
    sha256sum sport-vision-submit.tar | tee sport-vision-submit.tar.sha256)
  echo "READY: $work/sport-vision-submit.tar"
else
  echo "READY: save this instance as an image on the competition platform. Entry: /participant/run_all.sh"
fi
