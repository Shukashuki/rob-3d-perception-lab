#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
pilot=$(realpath -e "${1:?Pass the earlier pilot-data.tar.gz}")
account=rob498_rob598s002f26_class
shared="/scratch/${account}_root/$account/shared_data"
test -r "$shared/segmentation/classes.txt"
test -r "$pilot"
run=$(mktemp -d "$HOME/rob498-b150.XXXXXXXX")
job=$(sbatch --parsable --account="$account" --qos=class --output="$run/part-b-%j.log" \
    "$repo/scripts/greatlakes_part_b.sbatch" "$repo" "$run" "$shared" "$pilot")
printf 'Part B job: %s\nRun directory: %s\n' "$job" "$run"
