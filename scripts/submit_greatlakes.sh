#!/usr/bin/env bash
# Run from an authenticated Great Lakes login shell.
set -euo pipefail
export ROB498_STAGE_ONLY=0
case "${1:-}" in
    --pilot) export ROB498_PILOT=1 ;;
    --prepare-external) export ROB498_PILOT=1 ROB498_STAGE_ONLY=1 ;;
    "") export ROB498_PILOT=0 ;;
    *) printf 'Usage: bash %s [--pilot|--prepare-external]\n' "$0" >&2; exit 2 ;;
esac
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
account=rob498_rob598s002f26_class
course="/scratch/${account}_root/$account"
shared="$course/shared_data"
personal="$course/$USER"
if [[ $ROB498_STAGE_ONLY == 1 ]]; then
    personal="$HOME"
fi
personal="${ROB498_RUN_ROOT:-$personal}"
test -r "$shared/segmentation/classes.txt"
test -r "$shared/scannet_plus_plus/data/a08dda47a8/iphone/depth.bin"
if [[ $ROB498_PILOT == 0 ]]; then
    test -r "$shared/scannet_plus_plus/metadata/semantic_benchmark/top100.txt"
fi
test -d "$personal" && test -w "$personal"
gpu_time=04:00:00
run_label=rob498-lab1
if [[ $ROB498_PILOT == 1 ]]; then
    gpu_time=00:45:00
    run_label=rob498-pilot
fi
run=$(mktemp -d "$personal/$run_label-XXXXXXXX")
prep=$(sbatch --parsable --account="$account" --qos=class \
    --output="$run/prep-%j.log" "$repo/scripts/greatlakes_prepare.sbatch" "$repo" "$run" "$shared")
printf 'Run directory: %s\nCPU setup job: %s\n' "$run" "$prep"
if [[ $ROB498_STAGE_ONLY == 1 ]]; then
    printf 'Archive after CPU job succeeds: %s/pilot-data.tar.gz\n' "$run"
    exit 0
fi
gpu=$(sbatch --parsable --account="$account" --qos=class --dependency="afterok:${prep%%;*}" \
    --kill-on-invalid-dep=yes --time="$gpu_time" --output="$run/gpu-%j.log" \
    "$repo/scripts/greatlakes_experiment.sbatch" "$repo" "$run")
printf 'GPU job: %s\nResults: %s/results\n' "$gpu" "$run"
