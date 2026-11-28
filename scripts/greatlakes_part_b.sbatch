#!/bin/bash -l
#SBATCH --job-name=rob498-b150
#SBATCH --partition=spgpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -eo pipefail
umask 077
cd "$1"
run=$2
shared=$3
pilot=$4
module load mamba/py3.12
task_tmp=$(mktemp -d /tmp/rob498-b150.XXXXXXXX)
export TMPDIR="$task_tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
tar -xOzf "$pilot" splits.json > "$task_tmp/pilot-splits.json"
mamba create -y --prefix "$task_tmp/env" --override-channels -c conda-forge python=3.11 pip
py="$task_tmp/env/bin/python"
"$py" -m pip install --no-cache-dir 'numpy<2' scipy matplotlib torch==2.5.1 spconv-cu121==2.3.8
nvidia-smi -L
"$py" -u scripts/prepare_greatlakes.py --shared "$shared" --out "$run/data" \
    --segmentation-only --include-split "$task_tmp/pilot-splits.json" \
    --scene a08dda47a8 --seed 0 --train-count 135 --val-count 15
"$py" -u lab1/run_lab1.py --data "$run/data" --out "$run/results" --part b --seed 0 --epochs 2 \
    --obstacle-class 0 --obstacle-class 1 --obstacle-class 4 --obstacle-class 6 \
    --obstacle-class 9 --obstacle-class 11 --obstacle-class 12 --obstacle-class 13
