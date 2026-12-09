#!/usr/bin/env bash

source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z ${UGKP_INTERNAL_PRECISION_BITS:-} ]]; then
    exec bash "$source_root/tool/precision/build_dual.sh" --solver CHT
fi
solver_root="${source_root}/applications/CHT"
if [ -z "${WM_PROJECT_DIR:-}" ]; then echo "OpenFOAM environment is not loaded" >&2; exit 1; fi
set -euo pipefail
cd "${solver_root}"

cuda_home="${CUDA_HOME:-/usr/local/cuda}"
source "$source_root/tool/cuda_build_flags.sh"
ugkp_begin_build_record "$source_root"
cuda_arch="${UGKWP_CUDA_ARCH:-sm_89}"
log_phase="${UGKWP_CUDA_LOG_PHASE:-ugkpcht_upgrade}"
log_dir="${solver_root}/.build/build_logs/${log_phase}"
obj_dir="${solver_root}/Make/${WM_OPTIONS}/gpu"
lib_path="${solver_root}/gpu/libugkpcht_cuda_internal.a"
cuda_bin="${FOAM_USER_APPBIN}/CHT"

mkdir -p "${log_dir}" "${obj_dir}"
log="${log_dir}/cuda_solver_build_$(date +%Y%m%d_%H%M%S).log"

{
    echo "[cuda-build] solver_root=${solver_root}"
    echo "[cuda-build] cuda_home=${cuda_home}"
    echo "[cuda-build] cuda_arch=${cuda_arch}"
    echo "[cuda-build] WM_OPTIONS=${WM_OPTIONS}"

    rm -f "${lib_path}"

    probe_flags=()
    if [ "${UGKP_DEVELOPMENT_PROBES:-0}" = 1 ]; then
        probe_flags=(-DUGKP_DEVELOPMENT_PROBES=1)
    fi
    precision_bits=$(sed -n 's/.*compiledBits = \([0-9]*\).*/\1/p' "$source_root/common/PrecisionBuild.H")
    echo "[cuda-build] physical=$precision_bits time=64"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 --expt-relaxed-constexpr -DUGKWP_GAS_SPECIES="${UGKWP_GAS_SPECIES:-1}" -O3 -lineinfo --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC "${probe_flags[@]}" \
        -I"${solver_root}/thermal" -I"${solver_root}/../../common" \
        -c "${solver_root}/gpu/GpuResidentStrict.cu" \
        -o "${obj_dir}/GpuResidentStrict.o"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 --expt-relaxed-constexpr -DUGKWP_GAS_SPECIES="${UGKWP_GAS_SPECIES:-1}" -O3 -lineinfo --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC \
        -c "${solver_root}/gpu/GpuWallEnergy64.cu" \
        -o "${obj_dir}/GpuWallEnergy64.o"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 -O2 --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC \
        -c "${source_root}/common/gpu/SparseConjugateGradient.cu" \
        -o "${obj_dir}/SparseConjugateGradient.o"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 -O2 --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC \
        -c "${source_root}/common/gpu/SolidThermalProperties.cu" \
        -o "${obj_dir}/SolidThermalProperties.o"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 -O2 --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC \
        -c "${source_root}/common/gpu/ImplicitDiffusion.cu" \
        -o "${obj_dir}/ImplicitDiffusion.o"
    ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 -O2 --fmad=false \
        -arch="${cuda_arch}" -Xcompiler -fPIC \
        -c "${source_root}/common/gpu/ThermalFieldOperators.cu" \
        -o "${obj_dir}/ThermalFieldOperators.o"
    for unit in SolidThermalIteration ThermalEventGraph MieOpticalProperties DiscreteOrdinateRadiation ParticleRadiationMaterial; do
        ugkp_nvcc_unit "${NVCC:-$cuda_home/bin/nvcc}" "${ugkp_cuda_flags[@]}" -std=c++17 -O2 --fmad=false \
            -arch="${cuda_arch}" -Xcompiler -fPIC \
            -c "${source_root}/common/gpu/${unit}.cu" -o "${obj_dir}/${unit}.o"
    done
    ugkp_nvcc_wait
    ar rcs "${lib_path}" "${obj_dir}/GpuResidentStrict.o" "${obj_dir}/GpuWallEnergy64.o" "${obj_dir}/SparseConjugateGradient.o" "${obj_dir}/SolidThermalProperties.o" "${obj_dir}/SolidThermalIteration.o" "${obj_dir}/ThermalEventGraph.o" "${obj_dir}/ImplicitDiffusion.o" "${obj_dir}/ThermalFieldOperators.o" "${obj_dir}/MieOpticalProperties.o" "${obj_dir}/DiscreteOrdinateRadiation.o" "${obj_dir}/ParticleRadiationMaterial.o"

    host_flags="-DUGKWP_USE_CUDA -DUGKWP_GAS_SPECIES=${UGKWP_GAS_SPECIES:-1} -MMD"
    if ugkp_host_flags_changed "${solver_root}/Make/${WM_OPTIONS}/ugkp-host-flags" "${host_flags}"; then
        rm -f \
            "${solver_root}/Make/${WM_OPTIONS}/diluteUgkwpFoam.o" \
            "${solver_root}/Make/${WM_OPTIONS}/diluteUgkwpFoam.C.dep" \
            "${solver_root}/Make/${WM_OPTIONS}/thermal/"*.o \
            "${solver_root}/Make/${WM_OPTIONS}/thermal/"*.dep
    fi
    ugkp_host_prune_stale "Make/${WM_OPTIONS}"
    rm -f "${cuda_bin}"

    UGKWP_CUDA_EXE_INC="${host_flags}" \
    UGKWP_CUDA_EXE_LIBS="${lib_path} -L${cuda_home}/lib64 -lcudart" \
        wmake

    test -x "${cuda_bin}"
    echo "[cuda-build] cuda binary=${cuda_bin}"
} 2>&1 | tee "${log}"

echo "${log}"
python3 "$source_root/tool/precision/build_record.py" --binary "$FOAM_USER_APPBIN/CHT" \
    --arch "$cuda_arch" --species "${UGKWP_GAS_SPECIES:-1}" --nvcc "${NVCC:-$cuda_home/bin/nvcc}"
