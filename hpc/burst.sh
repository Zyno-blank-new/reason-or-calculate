#!/usr/bin/env bash
# Run a project script on the GPU of an interactive Burst session (Open OnDemand terminal or srun).
#   bash hpc/burst.sh scripts/reproduce_dhoka.py --limit 5 --configs full,cut4
# The first call builds the environment (hpc/setup.sh) inside the CUDA container.
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"
image="${PROJECT3_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}"
if ! command -v singularity >/dev/null || [[ ! -r "$image" ]]; then
    echo "Singularity or the CUDA image $image is not available here." >&2
    exit 1
fi

container=(singularity exec --nv --cleanenv --bind "$project_dir:$project_dir" --pwd "$project_dir")
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    container+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
container+=(--env "HF_HOME=$project_dir/.cache/huggingface" "$image")

if [[ ! -f .venv/.burst-ready ]]; then
    "${container[@]}" bash hpc/setup.sh
    touch .venv/.burst-ready
fi

if [[ $# -eq 0 ]]; then
    echo "usage: bash hpc/burst.sh scripts/<script>.py [args...]" >&2
    exit 2
fi
"${container[@]}" .venv/bin/python -c '
import torch
assert torch.cuda.device_count() == 1, f"expected one GPU, found {torch.cuda.device_count()}"
print("GPU:", torch.cuda.get_device_name())'
exec "${container[@]}" .venv/bin/python -u "$@"
