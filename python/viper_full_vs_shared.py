"""
No-regression check for the December 2026 port of VIPER-Shared's prior fix, guide and
training defaults into the full VIPER model (SupMultiviewDecomp).

On controlled shared-only data (sim/data/multi_view_shared_controlled/k.5; no
view-specific factors) both models are fitted with their run_methods defaults:
    shared  SupMultiviewShared, k = K + 10
    viper   SupMultiviewDecomp, k = K + 10 shared and 10 view-specific columns per view,
            O1 (include_view_factors False)
then local inference on the test set. With no view-specific signal the full model should
switch its specific columns off and predict about as well as VIPER-Shared.

Per fit: test MSE (posterior-predictive mean vs standardised test y), epochs, train and
local time; for viper the largest view-specific column strength and the number of
specific columns with strength >= 1 (whitened, unit-score scale); and the relative Gram
distance between the two models' fitted shared covariances, per view.
Output: sim/results/identification/viper_full_vs_shared.csv

usage: OMP_NUM_THREADS=2 python python/viper_full_vs_shared.py [--cells ...] [--reps 1,2]
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyro
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import identification_diagnostics as idd                                       # noqa: E402
from constants import Params, Sites                                            # noqa: E402
from run_methods import load_rds, process_data, train_model, train_model_locally  # noqa: E402

ROOT = os.path.join(os.path.dirname(HERE), "sim", "data", "multi_view_shared_controlled", "k.5")
OUT = os.path.join(os.path.dirname(HERE), "sim", "results", "identification", "viper_full_vs_shared.csv")
K_DELTA = 10
N_DRAWS = 200


def shared_gram(store, L):
    """Fitted shared covariance factor per view on the unit-score scale (whitened)."""
    m, sd = idd._np(store[Params.loc_Z]), idd._np(store[Params.scale_Z])
    R = idd._sym_sqrt((m.T @ m + np.diag((sd ** 2).sum(0))) / m.shape[0])
    out = []
    for l in range(L):
        w = idd._np(store[Params.a_psi_l.format(l=l)]) / idd._np(store[Params.b_psi_l.format(l=l)])
        out.append(idd.whiten(idd._np(store[Params.loc_Lambda_l.format(l=l)]) @ R, w))
    return out


def fit(model_type, sim, sim_te, seed):
    # shared loader for both: the data are identical; it only skips the absent true Gamma_l
    tr_sub, te_sub, dp = process_data(sim, sim_te, training_split=False, model_type="shared")
    L = len(dp["X_l_sd_list"])
    K = int(sim["K"])
    mc = {"k": K + K_DELTA, "dense_model": False}
    if model_type == "viper":
        mc.update(k_l_list=[K_DELTA] * L, include_view_factors=False)
    pyro.clear_param_store(); pyro.set_rng_seed(seed); torch.manual_seed(seed)
    t0 = time.time()
    model, _, _ = train_model(mc, {}, tr_sub, model_type=model_type, write=False)
    train_s = time.time() - t0
    store = pyro.get_param_store()
    G = shared_gram(store, L)
    row = {"epochs": model.total_epochs, "train_s": train_s}
    if model_type == "viper":
        f = idd.fit_loadings(store, L, K + K_DELTA)
        st = np.concatenate([(idd.whiten(Gm, w) ** 2).sum(0) for Gm, w in zip(f["Gamma"], f["inv_psi"])])
        row.update(max_specific_strength=float(st.max()), n_specific_ge1=int((st >= 1).sum()))
    t0 = time.time()
    model, teh, _ = train_model_locally(model, {}, te_sub, model_type=model_type)
    row["local_s"] = time.time() - t0
    draws = teh.predict(dp["test_X_l_list_clean"], N_DRAWS, [Sites.y_pred])
    yhat = draws[Sites.y_pred].mean(0).reshape(-1)
    row["test_mse"] = float(((yhat - dp["test_y_clean"].reshape(-1)) ** 2).mean())
    pyro.clear_param_store()
    return row, G


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="n500_P600_c1,n200_P600_c3,n500_P3000_c1")
    ap.add_argument("--reps", default="1,2")
    args = ap.parse_args()
    rows = []
    for cell in args.cells.split(","):
        for rep in [int(r) for r in args.reps.split(",")]:
            f = lambda s: os.path.join(ROOT, s, cell, f"sim_data_controlled_{cell}_rep{rep}.rds")
            sim, sim_te = load_rds(f("train")), load_rds(f("test"))
            res = {}
            for mt in ("shared", "viper"):
                r, G = fit(mt, sim, sim_te, 1000 + rep)
                res[mt] = G
                rows.append({"cell": cell, "rep": rep, "model": mt, **r})
                print(cell, rep, mt, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
            for l, (a, b) in enumerate(zip(res["shared"], res["viper"])):
                rows[-1][f"shared_gram_dist_v{l + 1}"] = idd.gram_distance(a, b)
            pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT)
