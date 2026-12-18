#!/usr/bin/env bash
# Run from the repository root after installing CUDA PyTorch and downloading deps.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
nksr_venv="${NKSR_VENV:-/home/alexc/pointcloud-nksr-venv}"
sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' "$nksr_venv/pyvenv.cfg"
"$nksr_venv/bin/pip" install --no-index --find-links algorithms/nksr_wheels python-pycg ninja GitPython pykdtree psutil 'numpy<2'
"$nksr_venv/bin/pip" install --no-deps --no-index --find-links algorithms/nksr_wheels torch-scatter
"$nksr_venv/bin/pip" install wheel
export CUDA_HOME="$project_dir/algorithms/cuda-12.8"
export PATH="$nksr_venv/bin:$CUDA_HOME/bin:$PATH"
export CXX=g++-12
export CC=gcc-12
export MAX_JOBS="${MAX_JOBS:-6}"
export TORCH_CUDA_ARCH_LIST=8.9
export TORCH_HOME="$project_dir/algorithms/torch_cache"
package_dir="$nksr_venv/lib/python3.12/site-packages"
export CPATH="$package_dir/nvidia/cusparse/include:$package_dir/nvidia/cusolver/include:$package_dir/nvidia/cublas/include:${CPATH:-}"
mkdir -p "$CUDA_HOME/lib64"
ln -sf "$package_dir/nvidia/cusparse/lib/libcusparse.so.12" "$CUDA_HOME/lib64/libcusparse.so"
ln -sf ../lib/libcudart.so "$CUDA_HOME/lib64/libcudart.so"
cd algorithms/NKSR/package
nksr_wheel="$project_dir/algorithms/nksr_wheels/nksr-1.0.3-cp312-cp312-linux_x86_64.whl"
if [[ -f "$nksr_wheel" ]]; then
    "$nksr_venv/bin/pip" install --no-deps "$nksr_wheel"
else
    "$nksr_venv/bin/pip" install -v --no-build-isolation --no-deps .
    python3 "$project_dir/algorithms/nksr_pack_binary.py"
fi
cd "$project_dir"
"$nksr_venv/bin/python" algorithms/nksr_smoke.py
