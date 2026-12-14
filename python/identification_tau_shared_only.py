"""E[tau] and strengths of a full-VIPER fit (k = K + 10, 10 specific columns per view, O1, viper
defaults) on shared-only controlled data, rep 1 of n500_P600_c1 and n500_P3000_c1.
usage: python python/identification_tau_shared_only.py sim/results/identification/diagnostics/tau_shared_only.csv"""
import sys, os, numpy as np, pandas as pd, pyro, torch, warnings
sys.path.insert(0, "python"); warnings.filterwarnings("ignore")
import identification_diagnostics as idd
from run_methods import load_rds, process_data, train_model
ROOT = "sim/data/multi_view_shared_controlled/k.5"; rows = []
for cell in ["n500_P600_c1", "n500_P3000_c1"]:
    f = lambda s: os.path.join(ROOT, s, cell, f"sim_data_controlled_{cell}_rep1.rds")
    sim, te = load_rds(f("train")), load_rds(f("test"))
    tr_sub, _, dp = process_data(sim, te, training_split=False, model_type="shared")
    L, K = len(dp["X_l_sd_list"]), int(sim["K"])
    pyro.clear_param_store(); pyro.set_rng_seed(1001); torch.manual_seed(1001)
    train_model({"k": K + 10, "dense_model": False, "k_l_list": [10] * L, "include_view_factors": False}, {}, tr_sub, model_type="viper", write=False)
    fit = idd.fit_loadings(pyro.get_param_store(), L, K + 10)
    for l in range(L):
        for blk, M, tau, pv in (("shared", fit["Lambda"][l], fit["tau_shared"][l], fit["prior_var_shared"][l]),
                                ("specific", fit["Gamma"][l], fit["tau_specific"][l], fit["prior_var_specific"][l])):
            st = (idd.whiten(M, fit["inv_psi"][l]) ** 2).sum(0)
            for j in range(M.shape[1]):
                rows.append(dict(cell=cell, view=l + 1, block=blk, col=j, p=M.shape[0], strength=float(st[j]), E_tau=float(tau[j]), prior_var=float(pv[j])))
pd.DataFrame(rows).to_csv(sys.argv[1], index=False); print("done")
