"""Figure: MGP E[tau] per fitted column, three full-VIPER fits (viper defaults, k = K + 10,
k_l = K_l + 10):
  rows 1-2  shared-only controlled data n500_P600_c1 / n500_P3000_c1, rep 1 (O1)
            (diagnostics/tau_shared_only.csv, identification_tau_shared_only.py)
  row 3     identification pilot cell L2_n500_th0_two_ort_O2 rep 1, start 1, epoch 1200
            (diagnostics/o2_column_trace.csv, identification_column_trace.py)
One panel per view; x = column (shared block, then the view's specific block); y = E[tau]
(log). Filled markers: whitened column strength >= 3 in that view (the column carries
signal); hollow: below. E[tau] = prod_{m<=h} E[delta_m] (fitted guide), the column's prior
precision scale: the prior variance of a loading is about 1 / (rho tau).
Output: sim/exploration/figures/identification_tau.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "sim/results/identification/diagnostics")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"shared": "#257de0", "specific": "#f47230"}
ON = 3.0

a = pd.read_csv(os.path.join(RES, "tau_shared_only.csv"))
b = pd.read_csv(os.path.join(RES, "o2_column_trace.csv"))
b = b[b.epoch == 1200].assign(cell="identification O2 cell (th0, two-sided)")
a["cell"] = "shared-only " + a.cell
fits = list(a.cell.unique()) + [b.cell.iloc[0]]
d = pd.concat([a[["cell", "view", "block", "col", "strength", "E_tau"]],
               b[["cell", "view", "block", "col", "strength", "E_tau"]]])

nv = int(d.view.max())
fig, ax = plt.subplots(len(fits), nv, figsize=(13, 9), sharey=True)
for i, f in enumerate(fits):
    for v in range(1, nv + 1):
        x = ax[i, v - 1]
        g = d[(d.cell == f) & (d.view == v)]
        if g.empty:
            x.axis("off")
            continue
        ks = int((g.block == "shared").sum())
        for blk, off in (("shared", 0), ("specific", ks)):
            h = g[g.block == blk]
            on = h.strength >= ON
            x.scatter(h.col[on] + off, h.E_tau[on], s=46, color=COL[blk], edgecolor="white", lw=1.5, zorder=3)
            x.scatter(h.col[~on] + off, h.E_tau[~on], s=40, facecolor="white", edgecolor=COL[blk], lw=1.5, zorder=3)
        x.axvline(ks - 0.5, color=INK2, lw=0.8)
        x.set_yscale("log")
        x.grid(color=GRID, lw=0.8); x.tick_params(colors=INK2, labelsize=8)
        for sp in x.spines.values():
            sp.set_color(GRID)
        x.set_title(f"{f}, view {v}", fontsize=9, color=INK, loc="left")
        if v == 1:
            x.set_ylabel("E[tau]  (log)", color=INK)
        if i == len(fits) - 1:
            x.set_xlabel("column: shared | view-specific", color=INK2)
h = [plt.Line2D([], [], ls="", marker="o", ms=8, color=COL["shared"], mec="white"),
     plt.Line2D([], [], ls="", marker="o", ms=8, color=COL["specific"], mec="white"),
     plt.Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=INK2)]
fig.legend(h, ["shared column, carries signal in this view (strength >= 3)",
               "view-specific column, carries signal", "hollow: strength < 3"],
           loc="upper center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(ROOT, "sim/exploration/figures/identification_tau.png")
fig.savefig(out, dpi=130)
print("wrote", out)
