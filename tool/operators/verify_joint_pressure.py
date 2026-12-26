"""Run the pressure-bed CUDA kernels with shuffled parcels and different grid sizes."""
import argparse
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
COMMON = HERE.parents[1] / "common"


def section(name, first, after):
    source = (COMMON / name).read_text()
    start = source.index(first)
    return source[start:source.index(after, start + len(first))]


def kernels():
    """Use the production kernels with a small device state and zero flight shift."""
    face = "gasNumerics/GpuPackingFaceResponse.cuh"
    bed = "GpuPackingReception.cuh"
    return "\n".join([
        '#include "GpuPackingMassGrid.cuh"',
        section("operators/snapshotParticleGasCouplingStateKernel.cuh",
                "__device__ __forceinline__ GpuReal flightVelocitySum",
                "__device__ __forceinline__ ParticleFlightVector particleFlightSum"),
        section(face, "struct PackingEndpoint", "__device__ bool packingEndpointOutside"),
        section(face, "__device__ inline bool packingSamePlane", "__device__ GpuReal packingRealizedParcelGain"),
        section(face, "struct PackingPressureFaces", "__device__ int packingIntervalContribution"),
        section("gasNumerics/GpuPackingProjectionCooperative.cuh",
                "__device__ __noinline__ void queueJointPackingPressure",
                "__device__ bool applyMobilePackingCorrectionToParticleDevice"),
        section(bed, "template<int N>\n__device__ __forceinline__ bool reducePackingRecipients",
                "__global__ void advancePackingBedKernel"),
        section(bed, "__global__ void clearPackingBedKernel", "__global__ void closePackingBedKernel"),
        section("operators/uniform01Device.cuh", "__device__ unsigned long long mixSeed",
                "__device__ GPU_OPERATOR_REAL uniform01Device"),
        section(bed, "__device__ inline bool modifyPackingMass", "__device__ inline bool tryPackingTransit"),
        section(bed, "constexpr int packingSelectBits", "template<bool Project>"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arch", default="native")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "JointPressureKernels.cuh").write_text(kernels())
    for bits in (32, 64):
        exe = output / f"joint-pressure-{bits}"
        subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O2",
                        "--expt-relaxed-constexpr", "--fmad=false", f"-arch={args.arch}",
                        f"-DFP_BITS={bits}", "-I", output, "-I", COMMON,
                        HERE / "JointPressure.cu", "-o", exe], check=True)
        print(f"FP{bits}", flush=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
