#!/usr/bin/env bash
# Batch version of hpc/burst.sh. Build the environment first (one interactive `bash hpc/burst.sh ...`).
#   sbatch hpc/job.slurm scripts/reproduce_dhoka.py
#   sbatch hpc/job.slurm scripts/reproduce_dhoka.py --max-new-tokens 512 --tag _cap512
#SBATCH --job-name=rorc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rorc-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}"
if [[ ! -f .venv/.burst-ready ]]; then
    echo "Environment not built: run 'bash hpc/burst.sh scripts/reproduce_dhoka.py --limit 5 --configs full,cut4' once in an interactive GPU session." >&2
    exit 1
fi
image="${PROJECT3_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}"
exec singularity exec --nv --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" \
    --env "HF_HOME=$PWD/.cache/huggingface,HF_HUB_OFFLINE=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" \
    "$image" .venv/bin/python -u "$@"
