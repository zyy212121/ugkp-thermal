"""Check gas operator fatal gates, resident clock updates, and publication order."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_all_shared_advance_and_courant_kernels_gate_fatal_before_work():
    launches = set()
    for name in ("GpuGasAdvance.cuh", "GpuGasCourant.cuh"):
        launches.update(re.findall(r"(\w+)(?:<[^;{}]*?>)?\s*<<<", (ROOT / "common" / name).read_text()))
    launches.update(("evaluateGasBoundaryLayerKernel", "evaluateGasBoundaryLayerTeamKernel"))
    common = ROOT / "common"
    sources = [
        path.read_text()
        for extension in ("*.cuh", "*.inc", "*.H")
        for path in common.rglob(extension)
    ]
    for kernel in sorted(launches):
        pattern = re.compile(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+" + kernel + r"\s*\([^;{}]*?\)\s*\{")
        bodies = [text[match.end():].split("\n}", 1)[0] for text in sources for match in pattern.finditer(text)]
        assert len(bodies) == 1, kernel
        body = bodies[0]
        if kernel in {"setResidentGasIntervalKernel", "finishResidentGasIntervalKernel"}:
            assert set(re.findall(r"\bstate\s*->\s*(\w+)", body)) == {"gasResidentInterval"}, kernel
            statement = re.sub(r"\s+", "", body)
            if kernel == "setResidentGasIntervalKernel":
                assert "*clock=interval;state->gasResidentInterval=interval;" in statement
            else:
                assert statement == "if(!blockIdx.x&&!threadIdx.x)state->gasResidentInterval.active=false;"
            continue
        prefix, gate, _ = body.partition("blockMayProceed")
        assert gate and len(prefix) < 180 and "threadIdx" not in prefix and "blockIdx" not in prefix, kernel
        assert "return" not in re.sub(r"if\s*\(!state\)\s*return\s*;", "", prefix), kernel


def test_mixture_frontend_publishes_clock_after_completed_public_advance():
    frontend = (ROOT / "applications/gasUGKP/diluteUgkwpFoam.C").read_text()
    loops = re.split(r"while\s*\(\s*runTime\.run\(\)\s*\)\s*\{", frontend)[1:]
    assert loops
    for loop in loops:
        before_write, *write = re.split(r"if\s*\(\s*runTime\.writeTime\(\)\s*\)", loop, maxsplit=1)
        assert write
        collection = re.search(r"const\s+auto\s+(\w+)\s*=\s*resident\.collectAdvance\(\s*&runTime\s*\)\s*;", before_write)
        assert collection and "resident.enqueueAdvance" in before_write[:collection.start()]
        publications = list(re.finditer(r"runTime\.publishAdvance\(\s*(\w+)\s*\)", before_write))
        assert len(publications) == 1
        assert publications[0].start() > collection.end()
        assert publications[0].group(1) == collection.group(1)
        assert not re.search(r"\+\+\s*runTime|runTime\s*\+\+", before_write)
    backend = (ROOT / "applications/gasUGKP/private_backend/GpuResidentStrict.cu").read_text()
    public = backend.split('extern "C" int ugkwpGpuResidentStrictAdvanceGasOnly', 1)[1]
    interval = public.split("advanceGasRequestedInterval<SharedGasTrialPolicy>", 1)[1].split("#ifndef", 1)[0]
    assert interval.index("SharedGasTrialPolicy::complete(s)") < interval.index("return result||completion")
