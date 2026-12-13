"""
Are the full-VIPER fits of the identification study converged? (docs/identification_study.md)

The study's fits use the untuned "scheduled" optimiser (Adam, lr 0.05, x0.9 every 10
epochs) with the elbo_min stopping rule and a 400-epoch cap. By epoch 400 the learning rate
is 0.05 x 0.9^40 = 7e-4, so a fit can stop because it has stopped moving, not because it has
reached the optimum. This script trains in chunks of --chunk epochs up to --max-epochs and
scores the study quantities at every checkpoint, for three optimiser arms:
    adam_fast, adam_slow   Adam with lr 0.05 x0.9 / x0.98 every 10 epochs (the old full-model
                setting and a slower decay; used only for the old-model check in
                convergence/old_model/: the full model uses AdagradRMSProp only)
    adagrad     AdagradRMSProp eta 0.3, t 0.005, 5 warm-up epochs: the tuned VIPER-Shared
                optimiser, the viper default since December 2026
    default_rule  one ordinary fit with every viper default, including the stopping rule
                (averaged change of Lambda and beta); scored once, at its stop
                (epoch = the stop epoch)
All arms: minibatch 50, one particle, the generating outcome version, starts 0 and 1 (as in
sim_run_identification.py).

Per checkpoint (one row per fit x checkpoint x view):
    loss            mean training loss (-ELBO per epoch, minibatch estimate) over the chunk
    shared_err_eff, specific_err_eff, sh_var_u_ratio, n_shared_moved   as in the study
    rel_excess_risk plug-in exact risk, (R - R*) / Var(y)
    dist_final_shared, dist_final_specific   relative Gram distance of the checkpoint's
                    effective shared / specific blocks to the same fit's last checkpoint
    elbo_min_stop   epoch at which the study's rule (stop once the lowest loss is sqrt(epoch)
                    epochs old) would have stopped this fit (adam_fast; NaN otherwise)
Output: sim/results/identification/convergence/<cell>_rep<r>.csv. Results for the model
before the December 2026 port (old guide, Adam default) are in convergence/old_model/.

usage: OMP_NUM_THREADS=2 python python/identification_convergence.py --task-id 1
       (task ids as in sim_run_identification.py --set pilot)
"""
import argparse
import math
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

import identification_diagnostics as idd                     # noqa: E402
import sim_run_identification as S                           # noqa: E402
from run_methods import load_rds, process_data, train_model  # noqa: E402

ARMS = {
    "adam_fast": ("scheduled", {"initial_lr": 0.05, "betas": (0.9, 0.999), "lr_step_size": 10,
                                "lr_decay_factor": 0.9}),
    "adam_slow": ("scheduled", {"initial_lr": 0.05, "betas": (0.9, 0.999), "lr_step_size": 10,
                                "lr_decay_factor": 0.98}),
    "adagrad":   ("adagrad", {"eta": 0.3, "t": 0.005, "delta": 1e-16, "warmup_epochs": 5}),
    "default_rule": (None, {}),
}
OUT_ROOT = os.path.join(os.path.dirname(HERE), "sim", "results", "identification", "convergence")


def elbo_min_stop(loss, min_epochs=50):
    """First epoch (1-based) at which the elbo_min rule fires: epoch > min_epochs and the
    lowest loss so far is more than sqrt(epoch) epochs old."""
    best, at = np.inf, 0
    for e, v in enumerate(loss, start=1):
        if v < best:
            best, at = v, e
        if e > min_epochs and e - at > math.sqrt(e):
            return e
    return np.nan


def score(fit, tr, a, dp, truth_cov, y_sd, include_view, R_star, var_y):
    L = len(fit["Lambda"])
    Lw = [idd.whiten(M, w) for M, w in zip(fit["Lambda"], fit["inv_psi"])]
    Gw = [idd.whiten(M, w) for M, w in zip(fit["Gamma"], fit["inv_psi"])]
    Le, Ge, moved = idd.effective_split(Lw, Gw, S.SHARED_RATIO)
    risk = S.plugin_risk(fit, dp, truth_cov, y_sd, include_view)
    rows = []
    for l in range(L):
        u = tr["Lambda"][l] @ a
        uh = u / np.linalg.norm(u)
        v_true = float(np.sum((tr["Lambda"][l].T @ uh) ** 2))
        rows.append({"view": l + 1,
                     "shared_err_eff": idd.gram_distance(tr["Lambda"][l], Le[l]),
                     "specific_err_eff": idd.gram_distance(tr["Gamma"][l], Ge[l]),
                     "sh_var_u_ratio": float(np.sum((Lw[l].T @ uh) ** 2)) / v_true,
                     "n_shared_moved": len(moved),
                     "rel_excess_risk": (risk - R_star) / var_y})
    return rows, (Le, Ge)


def run(task_id, arms, starts, max_epochs, chunk, out_root):
    row, rep = S.tasks("pilot")[task_id - 1]
    cell = row["cell"]
    os.makedirs(out_root, exist_ok=True)
    out_csv = os.path.join(out_root, f"{cell}_rep{rep}.csv")
    f = lambda s: os.path.join(S.ROOT, s, cell, f"sim_data_ident_{cell}_rep{rep}.rds")
    sim, sim_te = load_rds(f("train")), load_rds(f("test"))
    tr_sub, te_sub, dp = process_data(sim, sim_te, training_split=False, model_type="viper")
    L, K = int(sim["L"]), int(sim["K"])
    K_l_base = int(np.min(np.asarray(sim["K_l"]).reshape(-1)))
    k, k_l_list = K + S.K_DELTA, [K_l_base + S.K_DELTA] * L
    tr = S.truth_from(sim)
    a = np.asarray(sim["a"], dtype=float).reshape(-1)
    include_view = str(row["outcome"]) == "O2"
    S_true, c_true = S.true_cov(tr)
    R_star, var_y = float(sim["oracle"]["R_star"]), float(sim["oracle"]["var_y"])
    y_sd = float(np.asarray(sim["y"], dtype=float).reshape(-1).std(ddof=1))
    mc = {"k": k, "k_l_list": k_l_list, "include_view_factors": include_view,
          "dense_model": False, "shared_column_shrinkage": False}
    out = []
    for arm in arms:
        opt, oc = ARMS[arm]
        for start in starts:
            seed = rep * 100 + start
            init = None
            if start > 0:
                init = S.random_start([t for t in tr_sub.tensors[1:-1]], k, k_l_list, seed)
            pyro.clear_param_store(); pyro.set_rng_seed(seed); torch.manual_seed(seed)
            if arm == "default_rule":
                t0 = time.time()
                model, handler, _ = train_model(mc, {"max_epochs": max_epochs}, tr_sub, model_type="viper",
                                                write=False, init_values=init)
                fit = idd.fit_loadings(pyro.get_param_store(), L, k)
                r, _ = score(fit, tr, a, dp, (S_true, c_true, var_y), y_sd, include_view, R_star, var_y)
                lh = np.asarray(model.loss_history, float)
                for x in r:
                    x.update(cell=cell, rep=rep, arm=arm, start=start, epoch=model.total_epochs,
                             loss=float(lh[-chunk:].mean()), time_s=time.time() - t0,
                             dist_final_shared=np.nan, dist_final_specific=np.nan, elbo_min_stop=np.nan)
                out += r
                print(f"{cell} rep{rep} {arm} start {start}: stopped at {model.total_epochs} in "
                      f"{time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(out).to_csv(out_csv, index=False)
                continue
            tc = {**oc, "num_particles": 1, "minibatch_size": 50, "min_epochs": chunk, "max_epochs": chunk}
            t0 = time.time()
            model, handler, _ = train_model(mc, tc, tr_sub, model_type="viper", opt=opt, write=False,
                                            init_values=init)
            epoch, rows, blocks = chunk, [], []
            while True:
                fit = idd.fit_loadings(pyro.get_param_store(), L, k)
                r, blk = score(fit, tr, a, dp, (S_true, c_true, var_y), y_sd, include_view, R_star, var_y)
                lh = np.asarray(model.loss_history, float)
                for x in r:
                    x.update(cell=cell, rep=rep, arm=arm, start=start, epoch=epoch,
                             loss=float(lh[-chunk:].mean()), time_s=time.time() - t0)
                rows += r; blocks.append(blk)
                if epoch >= max_epochs:
                    break
                handler.do_inference(train_dataset=tr_sub, min_epochs=chunk, epochs=chunk,
                                     minibatch_flag=True, minibatch_size=50,
                                     variational_diff_func=np.mean, verbose=False)
                epoch += chunk
            Le_f, Ge_f = blocks[-1]
            i = 0
            for blk in blocks:
                for l in range(L):
                    rows[i]["dist_final_shared"] = idd.gram_distance(Le_f[l], blk[0][l]) if Le_f[l].shape[1] else np.nan
                    rows[i]["dist_final_specific"] = idd.gram_distance(Ge_f[l], blk[1][l])
                    i += 1
            stop = elbo_min_stop(np.asarray(model.loss_history, float)) if arm == "adam_fast" else np.nan
            for x in rows:
                x["elbo_min_stop"] = stop
            out += rows
            print(f"{cell} rep{rep} {arm} start {start}: {epoch} epochs in {time.time() - t0:.0f}s, "
                  f"elbo_min stop {stop}", flush=True)
            pd.DataFrame(out).to_csv(out_csv, index=False)
    print("wrote", out_csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--arms", default="default_rule,adagrad")
    ap.add_argument("--starts", default="0,1")
    ap.add_argument("--max-epochs", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--out-root", default=OUT_ROOT)
    args = ap.parse_args()
    run(args.task_id, args.arms.split(","), [int(s) for s in args.starts.split(",")],
        args.max_epochs, args.chunk, args.out_root)
