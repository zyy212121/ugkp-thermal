#!/usr/bin/env bash
set -eu
assets=$(cd "$(dirname "$0")" && pwd)
kind="$1"
binary=$(realpath "$2")
out=$(realpath -m "$3")
mkdir -p "$out" "$out/tmp"
export TMPDIR="$out/tmp" TEMP="$out/tmp" TMP="$out/tmp"
set +eu
source /opt/openfoam10/etc/bashrc
set -eu -o pipefail
export FSH_CUDA_BACKEND="$(dirname "$binary")/FSHCudaBackend"
read -r UGKP_DROP_SIGMA_SCALE UGKP_DROP_MU_SCALE < <(
    python3 -B -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["surface_tension_multiplier"],s["viscosity_multiplier"])' "$assets/$kind/impact-properties.json"
)
export UGKP_DROP_SIGMA_SCALE UGKP_DROP_MU_SCALE
if [[ "$#" -gt 3 ]]; then modes=("$4"); else modes=(before after); fi
for mode in "${modes[@]}"; do
    work="$out/$kind-$mode"
    if test -e "$work"; then echo "Run destination already exists: $work" >&2; exit 1; fi
    mkdir -p "$work"
    cp -a "$assets/$kind/0" "$assets/$kind/constant" "$assets/$kind/system" "$assets/$kind/assets" "$work/"
    blockMesh -case "$work" > "$work.mesh.log" 2>&1
    if grep -qF "gpuResidentSolidThermalCoupling true;" "$work/constant/particleProperties"; then
        blockMesh -case "$work" -region graphite >> "$work.mesh.log" 2>&1
    fi
    UGKP_DROP_RECOIL="$mode" "$binary" -case "$work" > "$work.log" 2>&1
done
