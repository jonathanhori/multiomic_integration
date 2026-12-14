"""Figure: what happens in view 1 of the O2 pilot fit (L2_n500_th0_two_ort_O2 rep 1, start 1)
around its shared-error dip.
  A  variance along u_1 = Lambda_1 a held by each fitted shared column (whitened), with the
     true shared and true specific variance along u_1
  B  shared column 4: strength in view 2 / strength in view 1, and the effective split's
     10 % threshold
  C  view-1 shared error after the effective split (the quantity in the convergence figure)
Data: diagnostics/o2_column_trace.csv (identification_column_trace.py; panels A, B) and
convergence/<cell>_rep1.csv (identification_convergence.py, arm adagrad, start 1; panel C).
Both runs use the same seed, start and settings (75- vs 25-epoch chunks).
Output: sim/exploration/figures/identification_column_trace.png"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
CELL = "L2_n500_th0_two_ort_O2"
RES = os.path.join(ROOT, "sim/results/identification")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C0, C4, OTHER = "#257de0", "#f47230", "#b8b8b8"

d = pd.read_csv(os.path.join(RES, "diagnostics/o2_column_trace.csv"))
conv = pd.read_csv(os.path.join(RES, f"convergence/{CELL}_rep1.csv"))
conv = conv[(conv.arm == "adagrad") & (conv.start == 1) & (conv.view == 1) & (conv.epoch <= 1200)]

# true variance along u_1 (psi = 1 in the generator, so the raw loadings are in noise units)
import sim_run_identification as S                                   # noqa: E402
from run_methods import load_rds                                      # noqa: E402
sim = load_rds(os.path.join(S.ROOT, "train", CELL, f"sim_data_ident_{CELL}_rep1.rds"))
tr = S.truth_from(sim)
a = np.asarray(sim["a"], float).reshape(-1)
u = tr["Lambda"][0] @ a
uh = u / np.linalg.norm(u)
true_sh = float(np.sum((tr["Lambda"][0].T @ uh) ** 2))
true_sp = float(np.sum((tr["Gamma"][0].T @ uh) ** 2))

v1 = d[(d.view == 1) & (d.block == "shared")]
s = d[d.block == "shared"].pivot_table(index="epoch", columns=["view", "col"], values="strength")
ratio = s[(2, 4)] / s[(1, 4)]
move = int(ratio.index[np.argmax(ratio.values < 0.1)])

fig, ax = plt.subplots(3, 1, figsize=(8.5, 10), sharex=True)
x = ax[0]
for c, g in v1.groupby("col"):
    if c in (0, 4):
        continue
    x.plot(g.epoch, g.along_u, color=OTHER, lw=1)
g0, g4 = v1[v1.col == 0], v1[v1.col == 4]
x.plot(g0.epoch, g0.along_u, color=C0, lw=2, marker="o", ms=4)
x.plot(g4.epoch, g4.along_u, color=C4, lw=2, marker="o", ms=4)
x.text(1210, g0.along_u.iloc[-1], "shared col 0\n(strong in both views)", color=INK, va="center", fontsize=8)
x.text(1210, g4.along_u.iloc[-1], "shared col 4\n(view 1 only after ~500)", color=INK, va="center", fontsize=8)
x.text(1210, 2, "other shared cols", color=INK2, va="center", fontsize=8)
for val, lab in ((true_sh, "truth: shared"), (true_sp, "truth: specific")):
    x.axhline(val, color=INK2, ls="--", lw=1)
    x.text(20, val + 1, f"{lab} = {val:.0f}", color=INK2, fontsize=8)
x.set_ylabel("variance along $u_1$\n(noise units)", color=INK)
x.set_title("A. View 1: which fitted column holds the variance along $u_1$", loc="left", fontsize=10, color=INK)

x = ax[1]
x.plot(ratio.index, ratio.values, color=C4, lw=2, marker="o", ms=4)
x.axhline(0.1, color=INK2, ls="--", lw=1)
x.text(20, 0.11, "10 % threshold: below it, col 4 counts as view-1 specific", color=INK2, fontsize=8)
x.set_yscale("log")
x.set_ylabel("col 4 strength:\nview 2 / view 1", color=INK)
x.set_title("B. Column 4 fades out of view 2", loc="left", fontsize=10, color=INK)

x = ax[2]
x.plot(conv.epoch, conv.shared_err_eff, color=INK, lw=2)
x.set_ylabel("view-1 shared error\n(after effective split)", color=INK)
x.set_xlabel("epoch", color=INK2)
x.set_title("C. The shared error the convergence figure shows", loc="left", fontsize=10, color=INK)

for x in ax:
    x.axvspan(move, 1200, color="#f5f5f5", zorder=0)
    x.grid(color=GRID, lw=0.8); x.tick_params(colors=INK2, labelsize=8)
    for sp in x.spines.values():
        sp.set_color(GRID)
ax[0].text(move + 10, ax[0].get_ylim()[1] * 0.93, "col 4 moved to view 1's specific block", fontsize=8, color=INK2)
ax[2].set_xlim(0, 1200)
fig.tight_layout(rect=(0, 0, 0.86, 1))
out = os.path.join(ROOT, "sim/exploration/figures/identification_column_trace.png")
fig.savefig(out, dpi=130)
print("wrote", out, "true shared/specific along u_1:", round(true_sh, 1), round(true_sp, 1), "move at", move)
