#!/usr/bin/env python
"""Prints Table 4 in the exact layout of the original manuscript (T = 100, 200, 600, 800, 1000;
mean +- SD across training seeds; best per PDE and horizon in bold), plus the n = 2000 means.

  python scripts/table4_original.py > table4_original.txt
"""
import glob
import json
import os

import numpy as np

RES = "results"
H = ["100", "200", "600", "800", "1000"]
PDES = [("heat", "Heat"), ("burgers", "Burgers"), ("fisher", r"\rev{Fisher--KPP}"),
        ("allen_cahn", r"\rev{Allen--Cahn}"), ("advection", "Advection"),
        ("burgers2d", r"\rev{2D Burgers}"), ("advection2d", r"\rev{2D advection}")]
MODELS = [("nca", "NCA"), ("pdenet", r"\rev{PDE-Net}"), ("icprcnn", r"\rev{IC-PR-CNN}"),
          ("fno", "FNO"), ("rescnn", r"\rev{Local CNN}"), ("pinn_mlp", r"\rev{PINN}")]


def runs(pde, model):
    out = []
    for p in glob.glob(os.path.join(RES, pde, model, "sig0", "seed*", "metrics.json")):
        m = json.load(open(p))
        if m.get("status") == "diverged_in_training":
            continue
        out.append(m)
    return out


def stats(rr, h):
    v = np.array([r["rel"][h]["mean"] for r in rr if h in r.get("rel", {})], float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else None)


for key, label in PDES:
    rows = []
    for mk, mlabel in MODELS:
        rr = runs(key, mk)
        if not rr and mk == "fno":
            rr = runs(key, "fno_lr0.0001")
        if not rr:
            continue
        rows.append((mlabel, [stats(rr, h) for h in H], stats(rr, "2000"), len(rr)))
    if not rows:
        continue
    best = [min(range(len(rows)), key=lambda i: rows[i][1][k][0] if rows[i][1][k][0] is not None else 1e9)
            for k in range(len(H))]
    print(f"\\multirow{{{len(rows)}}}{{*}}{{{label}}}")
    for i, (ml, st, s2000, ns) in enumerate(rows):
        cells = []
        for k, (mu, sd) in enumerate(st):
            if mu is None:
                c = "--"
            else:
                c = f"{mu:.3f}" + (f"{{\\pm}}{sd:.3f}" if sd is not None else "")
                c = f"\\mathbf{{{c}}}" if best[k] == i else c
                c = f"${c}$"
            cells.append(c)
        print(f"  & {ml} & " + " & ".join(cells) + f" \\\\   % seeds={ns}, n=2000 mean={s2000[0]}")
    print("\\addlinespace")
