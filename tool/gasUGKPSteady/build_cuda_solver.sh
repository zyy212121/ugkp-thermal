#!/usr/bin/env bash
set -euo pipefail
source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z ${UGKP_INTERNAL_PRECISION_BITS:-} ]]; then
    exec bash "$source_root/tool/precision/build_dual.sh" --solver gasUGKPSteady
fi
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
source "$source_root/tool/cuda_build_flags.sh"
ugkp_begin_build_record "$source_root"
gas_species="${UGKWP_GAS_SPECIES-2}"
build="${GAS_UGKP_STEADY_BUILD:-$source_root/applications/gasUGKPSteady/private_backend/build/$WM_OPTIONS}"
case "$build" in /*) ;; *) build="$PWD/$build";; esac
mkdir -p "$build" "$FOAM_USER_APPBIN"
ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 --expt-relaxed-constexpr \
 -DUGKWP_GAS_SPECIES="$gas_species" -O3 --fmad=true \
 -arch="${UGKWP_CUDA_ARCH:-sm_89}" -Xcompiler=-fPIC \
 -I"$source_root/applications/gasUGKP/gpu" -I"$source_root/common" \
 -c "$source_root/applications/gasUGKPSteady/private_backend/GpuSteadyBackend.cu" \
 -o "$build/GpuResidentStrict.o"
ugkp_nvcc_wait
rm -f "$build/libugkwp_steady_backend.a"
ar rcs "$build/libugkwp_steady_backend.a" "$build/GpuResidentStrict.o"
cd "$source_root/applications/gasUGKPSteady"
host_flags="-DUGKWP_USE_CUDA -DUGKWP_GAS_SPECIES=$gas_species -MMD"
if ugkp_host_flags_changed "Make/$WM_OPTIONS/ugkp-host-flags" "$host_flags"; then
  rm -f "Make/$WM_OPTIONS/gasUGKPSteady.o" "Make/$WM_OPTIONS/gasUGKPSteady.C.dep"
fi
ugkp_host_prune_stale "Make/$WM_OPTIONS"
rm -f "$FOAM_USER_APPBIN/gasUGKPSteady"
UGKWP_CUDA_EXE_INC="$host_flags" \
UGKWP_CUDA_EXE_LIBS="$build/libugkwp_steady_backend.a -L$cuda_home/lib64 -Wl,-rpath,$cuda_home/lib64 -lcudart" wmake
python3 "$source_root/tool/precision/build_record.py" --binary "$FOAM_USER_APPBIN/gasUGKPSteady" \
    --arch "${UGKWP_CUDA_ARCH:-sm_89}" --species "$gas_species" --nvcc "${NVCC:-$cuda_home/bin/nvcc}"
