#!/usr/bin/env bash
# Package the existing 135/15 segmentation split for an authorized compute host.
set -euo pipefail
umask 077

if [[ ${1:-} == --worker ]]; then
    cd "$2"
    destination=$3
    archive="$destination/rob498-b150-data.tar"
    for item in 'train 135' 'val 15'; do
        read -r split expected <<< "$item"
        count=$(find "segmentation/$split" -maxdepth 1 -name '*.npz' -printf . | wc -c)
        if [[ $count != "$expected" ]]; then
            printf '%s: expected %s scene files, found %s\n' "$split" "$expected" "$count" >&2
            exit 1
        fi
    done
    find segmentation/train segmentation/val -maxdepth 1 -name '*.npz' -print0 |
        sort -z |
        tar --dereference --no-recursion -cf "$archive.partial" \
            segmentation/classes.txt splits.json --null --files-from=-
    mv "$archive.partial" "$archive"
    (cd "$destination" && sha256sum "${archive##*/}") > "$archive.sha256"
    ls -lh "$archive" "$archive.sha256"
    exit 0
fi

job_id=${1:?Usage: bash scripts/export_greatlakes_b150.sh PART_B_JOB_ID}
[[ $job_id =~ ^[0-9]+$ ]] || exit 2
log=$(find "$HOME" -maxdepth 2 -type f -name "part-b-$job_id.log" -print -quit)
if [[ -z "$log" ]]; then
    printf 'No Part B run found for job %s\n' "$job_id" >&2
    exit 1
fi
source_data="$(dirname "$log")/data"
test -r "$source_data/splits.json"
test -r "$source_data/segmentation/classes.txt"
destination=$(mktemp -d "$HOME/rob498-b150-export-$job_id.XXXXXXXX")
worker=$(realpath -- "$0")
export_job=$(sbatch --parsable --account=rob498_rob598s002f26_class --qos=class \
    --partition=standard --job-name=rob498-b150-export --time=00:30:00 \
    --cpus-per-task=2 --mem=2G --output="$destination/export-%j.log" \
    "$worker" --worker "$source_data" "$destination")
printf 'Export job: %s\nArchive: %s/rob498-b150-data.tar\n' "$export_job" "$destination"
