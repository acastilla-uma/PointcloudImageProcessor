#!/usr/bin/env bash
# Rebuild the isolated runtime in persistent Linux storage.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
export NKSR_VENV="${NKSR_VENV:-/home/alexc/pointcloud-nksr-venv}"
python3 -m venv "$NKSR_VENV"
"$NKSR_VENV/bin/pip" install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
mkdir -p algorithms/nksr_wheels
"$NKSR_VENV/bin/pip" download python-pycg==1.0.3 ninja GitPython pykdtree psutil 'numpy<2' -d algorithms/nksr_wheels
"$NKSR_VENV/bin/pip" download torch-scatter --no-deps --no-index -f https://data.pyg.org/whl/torch-2.7.0+cu128.html -d algorithms/nksr_wheels
if [[ ! -x algorithms/cuda-12.8/bin/nvcc ]]; then
    python3 algorithms/nksr_cuda_setup.py
fi
bash algorithms/nksr_build.sh
