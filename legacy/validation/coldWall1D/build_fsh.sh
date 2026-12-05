#!/usr/bin/env bash
set -e
assets=$(cd "$(dirname "$0")" && pwd)
if test "$#" -eq 1; then
    out=$(realpath -m "$1")
    archive="$out/reference"
    mkdir -p "$archive"
    tar -xJf "$assets/fsh-reference-20260901.tar.xz" -C "$archive"
else
    archive=$(realpath "$1")
    out=$(realpath -m "$2")
fi
mkdir -p "$out/bin" "$out/tmp"
export TMPDIR="$out/tmp" TMP="$out/tmp" TEMP="$out/tmp" PYTHONDONTWRITEBYTECODE=1
python3 -B "$assets/stage_fsh.py" "$archive" "$out"
set +e
source /opt/openfoam10/etc/bashrc
set -e
export CUDA_HOME=/usr/local/cuda FOAM_USER_APPBIN="$out/bin"
bash "$out/source/applications/FSH/private_backend/build_private_backend.sh"
