#!/usr/bin/env bash
# Execute the project's NKSR adapter using the isolated Linux environment.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
nksr_venv="${NKSR_VENV:-/home/alexc/pointcloud-nksr-venv}"
if [[ ! -x "$nksr_venv/bin/python" ]]; then
    echo "Missing NKSR environment: $nksr_venv. Rebuild it using algorithms/nksr_setup.sh." >&2
    exit 2
fi
export TORCH_HOME="$project_dir/algorithms/torch_cache"
export PYTHONPATH="$project_dir:${PYTHONPATH:-}"
package_dir="$nksr_venv/lib/python3.12/site-packages"
cuda_libraries="$package_dir/torch/lib"
for library_dir in "$package_dir"/nvidia/*/lib; do
    cuda_libraries="$cuda_libraries:$library_dir"
done
export LD_LIBRARY_PATH="$cuda_libraries:${LD_LIBRARY_PATH:-}"
cd "$project_dir"
exec "$nksr_venv/bin/python" -m spf_tool.comparar_superficies run --method nksr "$@"
