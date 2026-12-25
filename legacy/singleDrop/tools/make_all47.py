#!/usr/bin/env python3
"""All 47 drops of the layer-2 validation (criterion.csv) as full-coupled CHT cases.
usage: make_all47.py <li template case> <drop5000 template case> <validation dir> <out root>
Inputs per drop from layer2_deposition/cases.txt and sg.txt: name D V Tp Twall rhoS theta wallRho wallCp wallK.
D < 2 mm: mesh of the Li 0.869 mm case, 4 ms; D = 5 mm: mesh of drop5000, 10 ms."""
import csv, json, subprocess, sys
from pathlib import Path
LI, G5, VAL, ROOT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
GEN = str(Path(__file__).with_name('gen_case.py'))
names = [r['name'] for r in csv.DictReader(open(VAL / 'layer2_deposition/criterion.csv', encoding='utf-8'))]
rows = {}
for f in ('cases.txt', 'sg.txt'):
    for l in open(VAL / 'layer2_deposition' / f):
        v = l.split()
        if len(v) == 10:
            rows[v[0]] = v
li = json.loads((Path(LI) / 'case.json').read_text())
g5 = json.loads((Path(G5) / 'case.json').read_text())
ROOT.mkdir(parents=True, exist_ok=True)
for n in names:
    _, D, V, Tp, Tw, rho, th, wr, wc, wk = rows[n]
    D = float(D)
    base, tpl = (dict(li, endTime=0.004), LI) if D < 0.002 else (dict(g5), G5)
    if D < 0.002 and 3.14159 / 6 * D ** 3 > 0.5 * base['Lcell'] ** 2 * base['H'] / base['nz']:
        base.update(Lcell=0.002, H=0.02)   # drop larger than half a gas cell (zhu35, zhu36): coarser gas mesh
    spec = dict(base, layer=2, case=n, kind='validation47', D=D, V=float(V), Tp=float(Tp), Twall=float(Tw),
                rho=float(rho), theta=float(th), solid={'rho': float(wr), 'Cp': float(wc), 'k': float(wk)})
    out = ROOT / n
    subprocess.run([sys.executable, GEN, tpl, str(out), json.dumps(spec)], check=True, stdout=subprocess.DEVNULL)
print(len(names), 'cases in', ROOT)
