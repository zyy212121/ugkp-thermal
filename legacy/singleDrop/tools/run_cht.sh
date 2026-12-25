#!/bin/bash
if ! command -v blockMesh >/dev/null; then
    source /opt/openfoam10/etc/bashrc >/dev/null || exit 1
fi
set -euo pipefail
root=${CHT_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
bin=$(realpath "${CHT_BIN:-$root/bin/.precision/32/CHT}")
[[ -x "$bin" && $# -gt 0 ]] || { echo "Specify CHT_BIN and one or more fresh cases" >&2; exit 2; }
export LD_LIBRARY_PATH="$root/lib:$(dirname "$bin"):${LD_LIBRARY_PATH:-}"
for case_dir in "$@"; do
    (
        cd "$case_dir"
        [[ -f 0/gpuResidentStrictParticles.dat && ! -e log.CHT ]] || { echo "Expected a fresh case at $PWD" >&2; exit 1; }
        blockMesh > log.blockMesh 2>&1
        blockMesh -region solid > log.blockMesh.solid 2>&1
        sha256sum "$bin" > run.meta
        "$bin" -case "$PWD" > log.CHT 2>&1
        grep '^THERMAL_RUN_COMPLETE' log.CHT
    )
done
