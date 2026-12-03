#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
project=$PWD
mkdir -p "$project/.experiment-tmp/cache" "$project/.experiment-tmp/matplotlib"
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$project/.experiment-tmp"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2

output="$(realpath -m "$1")"
steps=${2:-10000}
if (( $# > 1 )); then shift 2; else shift; fi
case "$output/" in
    "$project/"*) ;;
    *) printf 'Experiment output must stay inside UniFusion.\n' >&2; exit 2 ;;
esac
mkdir -p "$output"/{original,joint}
if (( $(df -PB1 "$project" | awk 'NR==2 {print $4}') < 32212254720 )); then
    printf 'Insufficient disk-space reserve.\n' >&2
    exit 2
fi
if [[ -e "$output/.running" ]] || ! mkdir "$output/.running"; then
    printf 'This experiment already has a run marker.\n' >&2
    exit 2
fi
trap 'rmdir "$output/.running"' EXIT

run_variant() {
    local variant=$1 devices=$2
    shift 2
    export CUDA_VISIBLE_DEVICES="$devices"
    local launcher=("$project/.venv-unifusion/bin/python" -m torch.distributed.run --standalone --nproc-per-node=4)
    local common=(experiments/vif_m3fd/compare.py --variant "$variant" --output "$output/$variant" --steps "$steps" "$@")
    "${launcher[@]}" "${common[@]}" train >> "$output/$variant/train.log" 2>&1
    "${launcher[@]}" "${common[@]}" test >> "$output/$variant/test.log" 2>&1
}

# Disable errexit in the parent while checking both exit codes. Each child keeps it enabled.
(set -e; run_variant original 0,1,2,3 "$@") &
original_pid=$!
(set -e; run_variant joint 4,5,6,7 "$@") &
joint_pid=$!
printf 'Experiment jobs launched: original PID %s, joint PID %s\n' "$original_pid" "$joint_pid"
set +e
wait "$original_pid"
original_status=$?
wait "$joint_pid"
joint_status=$?
set -e
printf 'original=%s\njoint=%s\n' "$original_status" "$joint_status" | tee "$output/status.txt"
if (( original_status || joint_status )); then
    exit 1
fi
"$project/.venv-unifusion/bin/python" experiments/vif_m3fd/report.py "$output"
