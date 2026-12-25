#!/usr/bin/env python3
"""GPU check cases for the rebound/deposition model (validation/implementation).
usage: make_rebound_cases.py <li template case> <goutier template case> <out root>
Zhu 2024 tungsten drops: ETFS case 5 and 8 (rebound speed), Acta Table 1 cases 14 and 27 (adhesion);
Goutier 5 mm drop5000 (deposit footprint). Built-in alumina at 2383.15 K."""
import json, subprocess, sys
from pathlib import Path
LI, GT, ROOT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
GEN = str(Path(__file__).with_name('gen_case.py'))
W = {25: {'rho': 19300, 'Cp': 132, 'k': 173}, 500: {'rho': 19200, 'Cp': 142, 'k': 125}, 1000: {'rho': 19100, 'Cp': 150, 'k': 112}}
base = dict(Tp=2383.15, Tgas=300.0, rho=2803.7577, theta=145, ncell=7, Lcell=0.0012820536, H=0.01, nz=10,
            Hs=0.005, nzs=40, endTime=0.003, deltaT=5e-07, writeInterval=2.5e-05)
zhu = [('zhu_case5', 0.000797, 1.733, 25, 'rebound'), ('zhu_case8', 0.000879, 1.228, 1000, 'rebound'),
       ('zhu14_adhesion', 0.00103, 2.25, 25, 'adhesion'), ('zhu27_adhesion', 0.00042, 5.05, 500, 'adhesion')]
for name, D, V, Tw, kind in zhu:
    spec = dict(base, case=name, kind=kind, D=D, V=V, Twall=Tw + 273.15, solid=W[Tw])
    subprocess.run([sys.executable, GEN, LI, str(ROOT / name), json.dumps(spec)], check=True)
g = json.loads((Path(GT) / 'case.json').read_text())
g.update(case='goutier_drop5000', kind='adhesion')
subprocess.run([sys.executable, GEN, GT, str(ROOT / 'goutier_drop5000'), json.dumps(g)], check=True)
