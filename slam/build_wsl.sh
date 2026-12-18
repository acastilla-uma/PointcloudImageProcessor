#!/usr/bin/env bash
# Build without ROS using pinned upstream sources. Run inside Ubuntu WSL.
set -euo pipefail
# WSL imports the Windows PATH. CMake otherwise probes every Windows directory
# for each library, causing long network-filesystem stalls and mixed toolchains.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_root=${SPF_SLAM_BUILD_ROOT:-"$HOME/.cache/spf-cartographer"}
jobs=${SPF_SLAM_BUILD_JOBS:-8}
cartographer_revision=27c15c92fa43ab221508add8597bdc0517a0cccb
ceres_revision=f68321e7de8929fbcdb95dd42877531e64f72f66
mkdir -p "$build_root"
build_root=$(cd -- "$build_root" && pwd)

for dependency in git cmake ninja python3 pkg-config; do
  command -v "$dependency" >/dev/null || { echo "Missing build dependency: $dependency" >&2; exit 2; }
done
# Ubuntu prerequisites (install once as root):
# apt-get install build-essential cmake ninja-build git libeigen3-dev \
#   libsuitesparse-dev libgoogle-glog-dev libgflags-dev liblua5.3-dev \
#   libprotobuf-dev protobuf-compiler libcairo2-dev libgmock-dev libabsl-dev \
#   libboost-iostreams-dev

checkout() {
  local remote=$1 directory=$2 revision=$3
  if [[ ! -d "$directory/.git" ]]; then
    git init "$directory"
    git -C "$directory" remote add origin "$remote"
  fi
  local current
  current=$(git -C "$directory" rev-parse HEAD 2>/dev/null || true)
  if [[ "$current" != "$revision" ]]; then
    if [[ -n "$current" ]] && [[ -n "$(git -C "$directory" status --porcelain)" ]]; then
      echo "Refusing to replace modified checkout: $directory" >&2; exit 2
    fi
    git -C "$directory" fetch --depth 1 origin "$revision"
    git -C "$directory" checkout --detach "$revision"
  fi
  [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]]
}

checkout https://github.com/ceres-solver/ceres-solver.git "$build_root/ceres-src" "$ceres_revision"
cmake -S "$build_root/ceres-src" -B "$build_root/ceres-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$build_root/ceres-install" \
  -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
  -DMINIGLOG=OFF -DSUITESPARSE=OFF -DCXSPARSE=OFF -DEIGENSPARSE=ON \
  -DBUILD_SHARED_LIBS=OFF -DCUDA=OFF
cmake --build "$build_root/ceres-build" --parallel "$jobs"
cmake --install "$build_root/ceres-build"

checkout https://github.com/unmannedlab/cartographer.git "$build_root/cartographer-src" "$cartographer_revision"
cartographer_source="$build_root/cartographer-src/src/cartographer"
# Ceres 2.1 retains the upstream LocalParameterization API but requires C++14.
# Ubuntu 24 has SuiteSparse 7, unsupported by Ceres 2.1's old discovery module.
# Use Ceres' Eigen sparse solver; both implement SPARSE_NORMAL_CHOLESKY.
# These are build compatibility changes; the SLAM algorithms are intact.
python3 - "$cartographer_source/cmake/functions.cmake" "$cartographer_source/CMakeLists.txt" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text()
if '-std=c++11' in text:
    path.write_text(text.replace('-std=c++11', '-std=c++14'))
elif '-std=c++14' not in text:
    raise SystemExit('Unexpected Cartographer compiler configuration')
path = pathlib.Path(sys.argv[2])
text = path.read_text()
if 'find_package(Ceres REQUIRED COMPONENTS SuiteSparse)' in text:
    path.write_text(text.replace('find_package(Ceres REQUIRED COMPONENTS SuiteSparse)',
                                 'find_package(Ceres REQUIRED)'))
elif 'find_package(Ceres REQUIRED)' not in text:
    raise SystemExit('Unexpected Cartographer Ceres dependency configuration')
PY
cmake -S "$script_dir/native" -B "$build_root/driver" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$build_root/ceres-install" \
  -DCARTOGRAPHER_SOURCE="$cartographer_source" \
  -DCARTOGRAPHER_CONFIGURATION_FILES_DIRECTORY="$build_root/config"
cmake --build "$build_root/driver" --target spf_cartographer --parallel "$jobs"
mkdir -p "$build_root/config"
cp "$cartographer_source"/configuration_files/*.lua "$build_root/config/"
cp "$script_dir/config/cartographer_rellis.lua" "$build_root/config/"
python3 - "$build_root/driver/build-info.json" "$cartographer_revision" "$ceres_revision" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    'status': 'built', 'cartographer_revision': sys.argv[2],
    'ceres_revision': sys.argv[3],
    'source_patch': 'Cartographer C++14; Ceres Eigen sparse instead of SuiteSparse requirement',
    'sparse_linear_algebra_library': 'EIGEN_SPARSE',
    'timing': 'rigid-header', 'tracking_frame': 'imu_link',
}, indent=2) + '\n')
PY
echo "SLAM executable: $build_root/driver/spf_cartographer"
echo "Configuration directory: $build_root/config"
