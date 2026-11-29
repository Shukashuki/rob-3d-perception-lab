#!/bin/bash -l
#SBATCH --job-name=rob498-lab1
#SBATCH --partition=spgpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -eo pipefail
cd "$1"
run=$2
module load mamba/py3.12 gcc/10.3.0 cuda/12.6
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export HF_HOME="$run/huggingface" TORCH_HOME="$run/torch"
export VGGT_WEIGHTS="$(< "$run/vggt_weights.path")"
export PATH="$run/env/bin:$PATH"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MAX_JOBS=4 PYTHONUNBUFFERED=1
nvidia-smi -L
python scripts/check_env.py --gpu
experiment_args=(--epochs 40 --seg-patience 5 --seg-min-epochs 10 --splat-iterations 30000
    --splat-early-stop --vggt-views 4 8 16 32 64 --vggt-warmup --tsdf-max-resolution 288)
if [[ ${ROB498_PILOT:-0} == 1 ]]; then
    experiment_args=(--epochs 2 --splat-iterations 300 --gt-samples 5000 --vggt-views 4 8 12 16)
else
    mapfile -t obstacle_ids < <(awk '
        $0 ~ /^(wall|floor|table|door|office chair|cabinet|bookshelf|chair)$/ {
            print NR - 1; print "Obstacle label: " $0 > "/dev/stderr"
        }' "$run/data/segmentation/classes.txt")
    if [[ ${#obstacle_ids[@]} == 0 ]]; then
        echo "None of the task obstacle labels occur in classes.txt" >&2
        exit 1
    fi
    for id in "${obstacle_ids[@]}"; do
        experiment_args+=(--obstacle-class "$id")
    done
fi
python lab1/run_lab1.py --data "$run/data" --out "$run/results" --part all \
    --seed 0 "${experiment_args[@]}"
