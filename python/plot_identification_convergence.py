"""Figure: convergence of the full-VIPER fits (ported defaults, AdagradRMSProp, k = K + 10)
from sim/results/identification/convergence/*.csv (identification_convergence.py).
Rows: pilot cells (rep 1). Columns: training loss above its epoch-3000 value (%), effective
shared split error, shared variance along u (fitted / true), distance of the shared block
to the same fit at epoch 3000. Lines: starts 0 and 1 trained 3000 epochs in 25-epoch chunks;
dashed vertical lines and dots: where the default stopping rule stopped an ordinary fit
from the same start, and its value there.
Output: sim/exploration/figures/identification_convergence.png"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "sim/results/identification/convergence/*.csv"))])
d["cell"] = d.cell.str.replace("L2_n500_", "")
COL = {0: "#257de0", 1: "#f47230"}            # categorical slots 1, 2 (validated pair)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
cols = [("loss", "loss above epoch 3000 (%)"), ("shared_err_eff", "shared error (effective)"),
        ("sh_var_u_ratio", "shared variance along u, fit / true"), ("dist_final_shared", "shared block: distance to epoch 3000")]
agg = {"loss": "first", "shared_err_eff": "mean", "sh_var_u_ratio": "mean", "dist_final_shared": "mean"}
cells = ["th90_one_par_O1", "th0_one_ort_O1", "th0_two_ort_O2", "th0_one_ort_O1_eqpair"]
fig, ax = plt.subplots(len(cells), len(cols), figsize=(15, 11), sharex=True)
for i, cell in enumerate(cells):
    for s in (0, 1):
        a = d[(d.cell == cell) & (d.arm == "adagrad") & (d.start == s)].groupby("epoch").agg(agg).reset_index()
        fin = a.loss.iloc[-1]
        a["loss"] = 100 * (a.loss - fin) / fin
        rr = d[(d.cell == cell) & (d.arm == "default_rule") & (d.start == s)]
        r = pd.Series({"epoch": rr.epoch.iloc[0], "shared_err_eff": rr.shared_err_eff.mean(),
                       "sh_var_u_ratio": rr.sh_var_u_ratio.mean()})
        for j, (c, lab) in enumerate(cols):
            x = ax[i, j]
            x.plot(a.epoch, a[c], color=COL[s], lw=2, label=f"start {s}")
            x.axvline(r.epoch, color=COL[s], lw=1, ls="--")
            if c in ("shared_err_eff", "sh_var_u_ratio"):
                x.plot([r.epoch], [r[c]], "o", ms=8, color=COL[s], mec="white", mew=2)
            x.grid(color=GRID, lw=0.8); x.tick_params(colors=INK2, labelsize=8)
            for sp in x.spines.values():
                sp.set_color(GRID)
            if i == 0:
                x.set_title(lab, fontsize=10, color=INK)
            if j == 0:
                x.set_ylabel(cell, fontsize=9, color=INK)
            if i == len(cells) - 1:
                x.set_xlabel("epoch", color=INK2)
    ax[i, 0].set_yscale("symlog", linthresh=0.05); ax[i, 0].set_ylim(bottom=0)
h, l = ax[0, 0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=INK2, ls="--", lw=1, marker="o", mfc=INK2, mec="white"))
l.append("default stopping rule: stop and value")
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(ROOT, "sim/exploration/figures/identification_convergence.png")
fig.savefig(out, dpi=130)
print("wrote", out)
