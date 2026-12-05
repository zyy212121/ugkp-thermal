#!/usr/bin/env bash
set -u
assets="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$assets/../../.." && pwd)"
output="$(realpath -m "${1:?supply a scratch output directory}")"
mkdir -p "$output" "$output/bin"
export TMPDIR="$output" TMP="$output" TEMP="$output" PYTHONDONTWRITEBYTECODE=1
set +u
source /opt/openfoam10/etc/bashrc
set -eu -o pipefail
python3 -B "$assets/stage_build.py" "$root" "$output/source"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" UGKP_INTERNAL_PRECISION_BITS=32 FOAM_USER_APPBIN="$output/bin" UGKWP_CUDA_ARCH="${UGKWP_CUDA_ARCH:-sm_89}"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
bash "$output/source/tool/CHT/build_cuda_solver.sh"
