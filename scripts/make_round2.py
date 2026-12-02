#!/usr/bin/env python
"""Round-2 review runs (ARRAY-D-26-05598_R1). Writes jobs/round2.txt with only the runs that are
not finished yet, longest first, and prints what is in it.

  python scripts/make_round2.py

  1  NCA without gates, heat + Burgers, 3 seeds     (Reviewer 3: no-gate ablation)
  2  NCA without gates, Allen-Cahn, 3 seeds         (Reviewer 3: "representative PDEs")
  8  local CNN, extra seeds on Fisher-KPP and 2D Burgers (Reviewers 3/4: no single-run entries)
  9  learning-rate check: NCA (with and without gates) at lr 1e-3 on Burgers, NCA at 1e-3 on advection
 10  gated NCA with the l1 gate penalty set to zero, Burgers (gates vs penalty)
"""
import hashlib
import os

GROUPS = [
    ("8  local CNN, Fisher-KPP + 2D Burgers, 3 seeds",
     [f"--pde {p} --model rescnn --sigma 0 --seed {s}" for p in ("fisher", "burgers2d") for s in (0, 1, 2)]),
    ("1  NCA without gates, heat + Burgers, 3 seeds",
     [f"--pde {p} --model nca_nogate --sigma 0 --seed {s}" for p in ("heat", "burgers") for s in (0, 1, 2)]),
    ("2  NCA without gates, Allen-Cahn, 3 seeds",
     [f"--pde allen_cahn --model nca_nogate --sigma 0 --seed {s}" for s in (0, 1, 2)]),
    ("9  lr 1e-3: NCA / NCA without gates (Burgers), NCA (advection)",
     [f"--pde {p} --model {m} --sigma 0 --seed {s} --lr 0.001"
      for p, m in (("burgers", "nca"), ("burgers", "nca_nogate"), ("advection", "nca")) for s in (0, 1, 2)]),
    ("10 gated NCA, l1 penalty 0, Burgers, 3 seeds",
     [f"--pde burgers --model nca --sigma 0 --seed {s} --l1 0" for s in (0, 1, 2)]),
]


def done(line):
    j = hashlib.sha1(line.encode()).hexdigest()[:16]
    return os.path.exists(f"results/_claims/{j}.done")


out = []
for name, lines in GROUPS:
    todo = [l for l in lines if not done(l)]
    print(f"{name:50s} {len(todo):2d} to run ({len(lines) - len(todo)} already done)")
    out += todo
os.makedirs("jobs", exist_ok=True)
open("jobs/round2.txt", "w").write("\n".join(out) + "\n")
print(f"jobs/round2.txt: {len(out)} runs")
