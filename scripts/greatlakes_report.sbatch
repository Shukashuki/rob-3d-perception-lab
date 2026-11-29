#!/bin/bash -l
#SBATCH --job-name=rob498-report
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
cd "$1"
run=$(realpath -e "$2")
e=$(realpath -e "$3")
out="$run/report-$SLURM_JOB_ID"
mkdir -- "$out"
module load mamba/py3.12 gcc/10.3.0 cuda/12.6
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$run/env/bin/python" -u scripts/report_geometry.py "$run" "$e/occupancy.json" "$out"
cp "$e/"{occupancy.json,tables.md,manifest.json} "$out"
cp "$run/results/"{segmentation.json,segmentation_ablation.png,splats.json,vggt.json,vggt_scaling.png} "$out"
tar -czf "$out.tar.gz" -C "$out" .
printf 'Report artifacts: %s\n' "$out.tar.gz"
