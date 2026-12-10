#!/usr/bin/env python3

from pathlib import Path
import os
import re


ROOT = Path(__file__).resolve().parents[1]
CASES_ROOT = Path(os.environ.get("UGKP_CASES_ROOT", ROOT.parent / "ugkp-thermal-cases"))
EXAMPLES = CASES_ROOT / "example"
TEST_CASES = CASES_ROOT / "test"

KEYS = (
    "gpuResidentStrict",
    "gpuResidentPureGasOnly",
    "gpuResidentDynamicInlet",
    "gpuResidentParticleCapacity",
    "gpuResidentMaxFaceWalkHops",
    "gpuResidentCourantUpdateInterval",
    "gpuResidentMaxDeltaTGrowth",
    "gpuCsrCellLocalPath",
    "gpuCsrHeavyReduction",
    "gpuCsrHeavyReductionAutoInterval",
    "gpuParticleBlockThreads",
    "gpuReductionBlockThreads",
    "gpuCsrWarpAggregatedBinning",
    "gpuCsrSplitPreDirectory",
    "gpuCsrLevel",
    "gpuResearchVariant",
    "bn",
)

DEFAULTS = {
    "gpuResidentPureGasOnly": "false",
    "gpuResidentDynamicInlet": "false",
    "gpuResidentParticleCapacity": "1000000",
    "gpuResidentMaxFaceWalkHops": "32",
    "gpuResidentCourantUpdateInterval": "1000",
    "gpuResidentMaxDeltaTGrowth": "1.05",
    "gpuCsrCellLocalPath": "false",
    "gpuCsrHeavyReduction": "false",
    "gpuCsrHeavyReductionAutoInterval": "100",
    "gpuParticleBlockThreads": "128",
    "gpuReductionBlockThreads": "128",
    "gpuCsrWarpAggregatedBinning": "false",
    "gpuCsrSplitPreDirectory": "true",
}


def scalar_value(text: str, key: str):
    match = re.search(
        rf"(?m)^\s*{re.escape(key)}\s+([^;\s]+)\s*;\s*$",
        text,
    )
    return match.group(1) if match else None


def migrate(path: Path) -> None:
    original = path.read_text()
    schedule = path.with_name("schedulingProperties")
    existing_schedule = schedule.read_text() if schedule.is_file() else ""
    values = dict(DEFAULTS)
    for key in KEYS:
        value = scalar_value(existing_schedule, key)
        if value is None:
            value = scalar_value(original, key)
        if value is not None and key not in ("bn", "gpuResidentStrict"):
            values[key] = value

    csr_level = values.get("gpuCsrLevel")
    work_distribution = re.search(r"workDistribution\s*\{([^}]*)\}", existing_schedule)
    boundary_face = "B1"
    if work_distribution:
        body = work_distribution.group(1)
        gas_cell = scalar_value(body, "gasCell")
        if gas_cell is not None:
            if csr_level is not None and csr_level != gas_cell:
                raise ValueError(f"{schedule}: gpuCsrLevel {csr_level} conflicts with workDistribution/gasCell {gas_cell}")
            csr_level = gas_cell
        boundary_face = scalar_value(body, "boundaryFace") or "B1"
    if csr_level == "auto" or values["gpuCsrHeavyReduction"] == "auto":
        raise ValueError(f"{schedule}: gasCell auto was retired (legacy/auto-csr); set L2 or L1 by hand")
    if csr_level is not None and csr_level not in ("L0", "L1", "L2"):
        raise ValueError(f"{path}: invalid gasCell level {csr_level!r}; valid values are L0, L1, L2")
    if boundary_face not in ("B0", "B1", "B2"):
        raise ValueError(f"{schedule}: invalid boundaryFace level {boundary_face!r}; valid values are B0, B1, B2")
    if csr_level is None:
        if values["gpuCsrHeavyReduction"] == "true":
            csr_level = "L2"
        elif values["gpuCsrCellLocalPath"] == "true":
            csr_level = "L1"
        else:
            csr_level = "L0"

    bn = scalar_value(original, "bn")
    if bn is not None:
        old_threads = str(1 << int(bn))
        if scalar_value(original, "gpuParticleBlockThreads") is None:
            values["gpuParticleBlockThreads"] = old_threads
        if scalar_value(original, "gpuReductionBlockThreads") is None:
            values["gpuReductionBlockThreads"] = old_threads

    cleaned = original
    for key in KEYS:
        cleaned = re.sub(
            rf"(?m)^\s*{re.escape(key)}\s+[^;\n]+;\s*\n?",
            "",
            cleaned,
        )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned.endswith("\n"):
        cleaned += "\n"
    path.write_text(cleaned)

    emitted = set(KEYS) | {"schemaVersion"}
    body = re.sub(r"(?s)FoamFile\s*\{.*?\}", "", existing_schedule)
    body = re.sub(r"(?s)workDistribution\s*\{.*?\}", "", body)
    extra_lines = "".join(
        f"{key:<31} {value};\n"
        for key, value in re.findall(r"(?m)^\s*(\w+)\s+([^;\n{}]+?)\s*;\s*$", body)
        if key not in emitted
    )
    if extra_lines:
        extra_lines = "\n" + extra_lines

    schedule.write_text(
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        "    class       dictionary;\n"
        "    location    \"constant\";\n"
        "    object      schedulingProperties;\n"
        "}\n\n"
        "schemaVersion 2;\n\n"
        f"gpuResidentPureGasOnly          {values['gpuResidentPureGasOnly']};\n"
        f"gpuResidentDynamicInlet         {values['gpuResidentDynamicInlet']};\n"
        f"gpuResidentParticleCapacity     {values['gpuResidentParticleCapacity']};\n"
        f"gpuResidentMaxFaceWalkHops      {values['gpuResidentMaxFaceWalkHops']};\n"
        f"gpuResidentCourantUpdateInterval {values['gpuResidentCourantUpdateInterval']};\n"
        f"gpuResidentMaxDeltaTGrowth      {values['gpuResidentMaxDeltaTGrowth']};\n\n"
        "workDistribution\n"
        "{\n"
        f"    gasCell      {csr_level};\n"
        f"    boundaryFace {boundary_face};\n"
        "}\n"
        "\n"
        f"gpuParticleBlockThreads         {values['gpuParticleBlockThreads']};\n"
        f"gpuReductionBlockThreads        {values['gpuReductionBlockThreads']};\n"
        f"{extra_lines}"
    )


def main() -> None:
    paths = sorted({path for directory in (EXAMPLES, TEST_CASES)
                    for path in directory.rglob("constant/particleProperties")})
    for path in paths:
        migrate(path)
    print(f"migrated={len(paths)}")


if __name__ == "__main__":
    main()
