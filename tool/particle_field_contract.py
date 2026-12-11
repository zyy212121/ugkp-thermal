#!/usr/bin/env python3





from pathlib import Path
import argparse
import json
import sys


def registry(meta):
    lines = ['#pragma once', '',
             '', '']
    groups = {}
    for field in meta['fields']:
        groups.setdefault(field['group'], []).append(field)
    for group, fields in groups.items():
        lines.append('#define GPU_PARTICLE_FIELDS_' + group + '(X) \\')
        for i, field in enumerate(fields):
            value = field['width_symbol'] if field['width'] != 1 else field['copy_value']
            lines.append('    X(' + ', '.join((field['name'], field['compact'], value)) + ')' + (' \\' if i + 1 < len(fields) else ''))
        lines.append('')
    return '\n'.join(lines)


def restart_fields(meta):
    fields = sorted((f for f in meta['fields'] if f['wire_order'] is not None), key=lambda f: f['wire_order'])
    return '\n' + ''.join(
        f'    {"profile" if f["name"] == "pColdNodeSpecificEnthalpy" else "field"}(v.{f["name"]}, begin*{f["width"]}u, count*{f["width"]}u);\n'
        for f in fields)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--generate', action='store_true', help='Write only the two generated field registries')
    args = ap.parse_args()
    root = args.root.resolve()
    meta = json.loads((root / 'common/ParticleFieldManifest.json').read_text())
    ordinals = [f['wire_order'] for f in meta['fields'] if f['wire_order'] is not None]
    if sorted(ordinals) != list(range(27)):
        raise ValueError('the field list must contain each of its 27 base wire ordinals exactly once')
    for field in meta['fields']:
        if field['wire_order'] is None and 'wire_alias' not in field and 'wire_extension' not in field:
            raise ValueError('persistent field lacks an explicit restart mapping: ' + field['name'])
    generated = {'GpuParticleFields.cuh': registry(meta), 'GpuParticleRestartFields.inl': restart_fields(meta)}
    for name, data in generated.items():
        path = root / 'common' / name
        if args.generate:
            path.write_text(data)
        elif path.read_text() != data:
            raise ValueError('generated field registry drift: ' + name)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print('particle field contract error:', exc, file=sys.stderr)
        raise SystemExit(1)
