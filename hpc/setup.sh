#!/usr/bin/env bash
# Build the Python environment and download the model and data. Needs internet.
# Usually called by hpc/burst.sh inside the CUDA container; safe to run again.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_command=${PROJECT3_PYTHON:-python3}
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
mkdir -p results logs

# The container's Python has no ensurepip, so create the venv without pip and bootstrap pip
# separately (same approach as Project 2).
if [[ ! -x .venv/bin/python || ! -f .venv/bin/activate ]]; then
    rm -rf .venv
    "$python_command" -m venv --without-pip .venv
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    if ! .venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1; then
        echo "Bootstrapping pip with get-pip.py"
        .venv/bin/python - <<'PYTHON'
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

with TemporaryDirectory(prefix="project3-pip-") as folder:
    installer = Path(folder) / "get-pip.py"
    with urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60) as response:
        installer.write_bytes(response.read())
    subprocess.run([sys.executable, str(installer)], check=True)
PYTHON
    fi
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > results/pip-freeze.txt
.venv/bin/python scripts/fetch.py
.venv/bin/python -m pytest -q tests
