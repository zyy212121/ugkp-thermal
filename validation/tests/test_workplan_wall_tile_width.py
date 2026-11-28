from validation.tools.paths import SOURCE_ROOT
import pytest


@pytest.mark.parametrize("workers", [1, 3, 11, 13, 32, 164, 513, 2048])
@pytest.mark.parametrize("faces", [1, 7, 48, 164, 1025])
def test_each_active_wall_slot_has_one_warp(workers, faces):
    owners = [slot for worker in range(workers) for slot in range(worker, faces, workers)]
    assert sorted(owners) == list(range(faces))


def test_production_nonlinear_wall_uses_one_warp_per_workspace():
    source = (SOURCE_ROOT / "common/operators/evaluateGasBoundaryLayerKernel.cuh").read_text()
    assert "const int worker = blockIdx.x;" in source
    assert "const ugkwp::gaswall::detail::CudaWallTeam team{};" in source
    assert "constexpr int width = ugkwp::gaswall::detail::wallWarpWidth;" in source
    assert "evaluateGasBoundaryLayerTeamKernel<Capture,N><<<workers,width,0,stream>>>" in source
    assert "slot += workers" in source
