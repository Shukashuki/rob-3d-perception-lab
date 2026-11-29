#!/bin/bash -l
#SBATCH --job-name=rob498-e
#SBATCH --partition=spgpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$1"
run=$(realpath -e "$2")
original="$run/results"
artifacts=(segmentation.json segmentation.pt splats.json splats.npz vggt.json vggt.npz)
for name in "${artifacts[@]}"; do
    test -s "$original/$name" || { printf 'Missing Part B/C/D artifact: %s\n' "$original/$name" >&2; exit 1; }
done
out="$original/e-$SLURM_JOB_ID"
mkdir -- "$out"
for name in "${artifacts[@]}"; do
    ln -s "$original/$name" "$out/$name"
done
module load mamba/py3.12 gcc/10.3.0 cuda/12.6
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
printf 'Part E results: %s\n' "$out"
"$run/env/bin/python" lab1/run_lab1.py --data "$run/data" --out "$out" --part e \
    --seed 0 --tsdf-voxel-size 0.04 --tsdf-max-resolution 288
