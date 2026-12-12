#!/usr/bin/env bash

source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd) || exit 1
if [[ -z ${WM_PROJECT_DIR:-} ]]; then
    source "${OPENFOAM_BASHRC:-/opt/openfoam10/etc/bashrc}"
fi
set -euo pipefail
output_bin="${FOAM_USER_APPBIN:-$source_root/bin}"
case "$output_bin" in /*) ;; *) output_bin="$PWD/$output_bin";; esac
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export NVCC="$CUDA_HOME/bin/nvcc"
if [[ -z ${EIGEN3_INCLUDE_DIR:-} && -f "$source_root/../opt/eigen/usr/include/eigen3/Eigen/Core" ]]; then
    export EIGEN3_INCLUDE_DIR="$source_root/../opt/eigen/usr/include/eigen3"
fi
export WM_NCOMPPROCS="${WM_NCOMPPROCS:-4}"
precisions=(${UGKP_BUILD_PRECISIONS:-64 32})
for bits in "${precisions[@]}"; do
    case "$bits" in 32|64) ;; *) echo "UGKP_BUILD_PRECISIONS accepts 32 and 64: $bits" >&2; exit 2;; esac
done
solvers=(gasUGKP gasUGKPSteady CHT CHMT)
selected_solver=""
if [[ ${1:-} == --solver && $# == 2 ]]; then
    case "$2" in
        gasUGKP|gasUGKPSteady|CHT|CHMT) selected_solver="$2"; solvers=("$2");;
        *) echo "Unknown solver: $2" >&2; exit 2;;
    esac
elif [[ $# != 0 ]]; then
    echo "Usage: build_dual.sh [--solver gasUGKP|gasUGKPSteady|CHT|CHMT]" >&2
    exit 2
fi
case "${UGKP_PARALLEL_PRECISIONS:-1}" in
    0|1) ;;
    *) echo "UGKP_PARALLEL_PRECISIONS must be 0 or 1" >&2; exit 2;;
esac
build_tree() {
    local bits="$1" tree="$2"
    (
        export UGKP_INTERNAL_PRECISION_BITS="$bits"
        export FOAM_USER_APPBIN="$tree/bin"
        export FOAM_USER_LIBBIN="$tree/lib"
        export GAS_UGKP_BUILD="$tree/applications/gasUGKP/private_backend/build/$WM_OPTIONS"
        export GAS_UGKP_STEADY_BUILD="$tree/applications/gasUGKPSteady/private_backend/build/$WM_OPTIONS"
        export CHMT_BUILD="$tree/applications/CHMT/.build/native"
        export UGKWP_CUDA_EXE_INC="-I$CUDA_HOME/include -DUGKWP_USE_CUDA"
        mkdir -p "$FOAM_USER_APPBIN" "$FOAM_USER_LIBBIN"
        if [[ -z "$selected_solver" ]]; then
            bash "$tree/Allwmake"
        elif [[ "$selected_solver" == CHMT ]]; then
            bash "$tree/applications/CHMT/Allwmake"
        else
            bash "$tree/tool/$selected_solver/build_cuda_solver.sh"
        fi
    )
}
trees=()
for bits in "${precisions[@]}"; do
    trees+=("$(python3 "$source_root/tool/precision/materialize_sources.py" \
        --source-root "$source_root" --precision "$bits")")
done
if [[ "${UGKP_PARALLEL_PRECISIONS:-1}" == 1 && ${#precisions[@]} -gt 1 ]]; then
    pids=()
    for index in "${!precisions[@]}"; do
        bits="${precisions[$index]}"
        echo "=== Building independent FP$bits solver tree in parallel: ${trees[$index]} ==="
        build_tree "$bits" "${trees[$index]}" >"${trees[$index]}/../build-fp$bits.log" 2>&1 &
        pids+=($!)
    done
    failed=0
    for index in "${!precisions[@]}"; do
        wait "${pids[$index]}" || failed=1
        echo "=== FP${precisions[$index]} build output ==="
        cat "${trees[$index]}/../build-fp${precisions[$index]}.log"
    done
    [[ "$failed" == 0 ]] || { echo "Parallel precision build failed" >&2; exit 1; }
else
    for index in "${!precisions[@]}"; do
        echo "=== Building independent FP${precisions[$index]} solver tree: ${trees[$index]} ==="
        build_tree "${precisions[$index]}" "${trees[$index]}"
    done
fi
bash "$source_root/tool/precision/build_launcher.sh"
launcher="${UGKP_LAUNCHER_BUILD:-$source_root/.build/precision/launcher}/ugkpPrecisionLauncher"

mkdir -p "$output_bin/.precision/32" "$output_bin/.precision/64"
for bits in "${precisions[@]}"; do
    tree="$source_root/.build/precision/fp$bits/source"
    for solver in "${solvers[@]}"; do
        install -m 755 "$tree/bin/$solver" "$output_bin/.precision/$bits/$solver"
        install -m 644 "$tree/bin/$solver.build.json" "$output_bin/.precision/$bits/$solver.build.json"
    done
done
for solver in "${solvers[@]}"; do
    install -m 755 "$launcher" "$output_bin/$solver"
done
echo "=== Dual-precision executables ==="
for solver in "${solvers[@]}"; do
    sha256sum "$output_bin/$solver"
    for bits in "${precisions[@]}"; do
        sha256sum "$output_bin/.precision/$bits/$solver"
    done
done
