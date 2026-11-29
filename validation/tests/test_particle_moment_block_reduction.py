from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("pruned_tree", [0, 1])
def test_particle_moment_component_tree(tmp_path, pruned_tree):
    nvcc = shutil.which("nvcc")
    smi = shutil.which("nvidia-smi")
    if not nvcc or not smi:
        pytest.skip("CUDA and an NVIDIA GPU are required")
    cards = subprocess.run([smi, "-L"], capture_output=True, text=True)
    if cards.returncode or "GPU " not in cards.stdout:
        pytest.skip("A CUDA device is required")
    binary = tmp_path / "particle_moment_block_reduction"
    subprocess.run([
        nvcc, "-std=c++17", "-O2", "-arch=native", "--fmad=false",
        f"-DGPU_BLOCK_REDUCTION_PRUNED_TREE={pruned_tree}", f"-I{ROOT / 'common'}",
        str(Path(__file__).with_name("particle_moment_block_reduction.cu")), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
