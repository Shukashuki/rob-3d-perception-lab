#!/bin/bash -l
#SBATCH --job-name=rob498-prep
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eo pipefail
cd "$1"
run=$2
shared=$3
umask 077
module load mamba/py3.12
export HF_HOME="$run/huggingface" TORCH_HOME="$run/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
env_prefix="$run/env"
staged_data="$run/data"
if [[ ${ROB498_STAGE_ONLY:-0} == 1 ]]; then
    # Great Lakes clears each job's private node-local /tmp at exit.
    task_tmp=$(mktemp -d /tmp/rob498-prep.XXXXXXXX)
    env_prefix="$task_tmp/env"
    staged_data="$task_tmp/data"
    export TMPDIR="$task_tmp"
    mamba create -y --prefix "$env_prefix" --override-channels -c conda-forge python=3.11 pip
    "$env_prefix/bin/python" -m pip install --no-cache-dir 'numpy<2' scipy 'opencv-python-headless<4.12' \
        open3d==0.18.0 pillow plyfile lz4
else
    mamba env create --prefix "$run/env" --file environment.yml
    "$run/env/bin/python" -m pip install -e .
    "$run/env/bin/python" -m pytest -q -p no:cacheprovider
fi
py="$env_prefix/bin/python"
prep_args=(--train-count 135 --val-count 15 --top100 --frame-stride 10 --max-frames 200
    --width 960 --include-split configs/lab1_split.json)
if [[ ${ROB498_PILOT:-0} == 1 ]]; then
    prep_args=(--train-count 8 --val-count 2 --max-frames 40 --width 384)
fi
"$py" -u scripts/prepare_greatlakes.py --shared "$shared" --out "$staged_data" \
    --scene a08dda47a8 "${prep_args[@]}"
if [[ ${ROB498_STAGE_ONLY:-0} == 1 ]]; then
    # The staged split contains links to the selected course files. Package
    # their contents so the archive works off cluster.
    cd "$run"
    du -shL "$staged_data"
    tar --dereference -czf pilot-data.tar.gz.partial -C "$staged_data" segmentation eval_scene splits.json
    mv pilot-data.tar.gz.partial pilot-data.tar.gz
    sha256sum pilot-data.tar.gz > pilot-data.tar.gz.sha256
    printf 'Transfer archive: %s/pilot-data.tar.gz\n' "$run"
    exit 0
fi
"$py" -c 'import torchvision.models as m; m.AlexNet_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
if [[ -n ${VGGT_WEIGHTS:-} ]]; then
    realpath -e "$VGGT_WEIGHTS" > "$run/vggt_weights.path"
else
    "$py" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("facebook/VGGT-1B", "model.pt"))' > "$run/vggt_weights.path"
fi
