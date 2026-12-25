"""Identify the selected precision source tree and its native solver binary."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from materialize_sources import inputs, source_identity


def source_record(root: Path, *, include_files: bool = False) -> dict:
    root = root.resolve()
    manifest = root.parent / 'source-manifest.json'
    overrides = None
    if root.name == 'source' and manifest.is_file():
        selection = json.loads(manifest.read_text())
        names = selection['files']
        overrides = selection.get('precisionOverrides')
        commit = selection['sourceCommit']
    else:
        kind, commit = source_identity(root)
        names = inputs(root, kind)

    declared = os.environ.get('UGKP_ARCHIVE_BASE_COMMIT')
    if declared and not re.fullmatch(r'[0-9a-f]{40}', declared):
        raise ValueError('UGKP_ARCHIVE_BASE_COMMIT must be a full Git commit hash')
    if commit and declared and commit != declared:
        raise ValueError('archive base commit differs from the source Git commit')

    digest = hashlib.sha256()
    files = {}
    override_names = set(overrides or ())
    for name in sorted(map(str, names)):
        path = root / name
        link = path.is_symlink()
        content = os.fsencode(os.readlink(path)) if link else path.read_bytes()
        checksum = hashlib.sha256(content).digest()
        origin = 'precision/fp32/' + name if name in override_names else name
        digest.update(os.fsencode(origin) + b'\0' + (b'L' if link else b'F') + checksum)
        if include_files:
            files[name] = {'link': os.fsdecode(content)} if link else checksum.hex()

    header = (root / 'common/PrecisionBuild.H').read_text()
    bits = int(re.search(r'compiledBits\s*=\s*(32|64)\s*;', header).group(1))
    record = dict(precision=bits, sourceCommit=commit or declared,
                commitOrigin='git' if commit else ('archive declaration' if declared else None),
                selectedTreeSHA256=digest.hexdigest(), selectedFileCount=len(names))
    if include_files:
        record.update(selectedFiles=files, precisionOverrides=overrides)
    return record


def version(executable: str) -> str:
    return subprocess.check_output([executable, '--version'], text=True).strip()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    if sys.argv[1:] == ['--begin']:
        print(json.dumps(source_record(root), sort_keys=True))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--arch', required=True)
    parser.add_argument('--species', type=int, required=True)
    parser.add_argument('--nvcc', required=True)
    args = parser.parse_args()
    record = source_record(root, include_files=True)
    command_log = os.environ.get('UGKP_BUILD_COMMAND_LOG')
    if command_log:
        entries = [json.loads(line) for line in Path(command_log).read_text().splitlines()]
        if not entries or entries[0] != {k: v for k, v in record.items()
                                         if k not in ('selectedFiles', 'precisionOverrides')}:
            raise ValueError('selected sources changed during the build')
        record['cudaCommands'] = entries[1:]
    record.update(solver=args.binary.name, binarySHA256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                  cudaArch=args.arch, speciesCount=args.species, cudaCompiler=version(args.nvcc),
                  cudaFastCompile=os.environ.get('UGKWP_CUDA_FAST_COMPILE', 'unspecified'),
                  buildEnvironment={name: os.environ[name] for name in (
                      'WM_OPTIONS', 'WM_PROJECT_VERSION', 'WM_CXX', 'CXX', 'CUDA_HOME',
                      'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'GAS_UGKP_FMAD',
                      'UGKP_DEVELOPMENT_PROBES') if name in os.environ})
    target = args.binary.with_name(args.binary.name + '.build.json')
    pending = target.with_name(target.name + '.' + str(os.getpid()) + '.tmp')
    try:
        pending.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
