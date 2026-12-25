#!/bin/bash
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
source /opt/openfoam10/etc/bashrc
set -e
export UGKP_ROOT=$root
work=${DEM_BUILD:-$HOME/dem-cmp/build}
rm -rf "$work/ugkpDemFoam"
mkdir -p "$work"
cp -r "$root/legacy/applications/ugkpDemFoam" "$work/"
cd "$work/ugkpDemFoam"
wmake -j "${DEM_JOBS:-16}"
ls -la "$FOAM_USER_APPBIN/ugkpDemFoam"
