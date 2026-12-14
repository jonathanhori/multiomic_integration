"""Per-column trace of one full-VIPER fit: pilot cell L2_n500_th0_two_ort_O2 rep 1, start 1
(random start, AdagradRMSProp viper defaults, 75-epoch chunks to 1200). Per checkpoint, view and
column: whitened strength, variance along u_l = Lambda_l a (whitened, unit u), beta, E[tau].
usage: python python/identification_column_trace.py sim/results/identification/diagnostics/o2_column_trace.csv"""
import sys, os, numpy as np, pandas as pd, pyro, torch, warnings
sys.path.insert(0, "python"); warnings.filterwarnings("ignore")
import sim_run_identification as S, identification_diagnostics as idd
from run_methods import load_rds, process_data, train_model
tasks = S.tasks("pilot"); row, rep = next((r, p) for r, p in tasks if r["cell"].endswith("th0_two_ort_O2") and p == 1)
cell = row["cell"]; f = lambda s: os.path.join(S.ROOT, s, cell, f"sim_data_ident_{cell}_rep{rep}.rds")
sim, sim_te = load_rds(f("train")), load_rds(f("test"))
tr_sub, _, dp = process_data(sim, sim_te, training_split=False, model_type="viper")
L, K = int(sim["L"]), int(sim["K"]); Kl = int(np.min(np.asarray(sim["K_l"]).reshape(-1)))
k, kl = K + S.K_DELTA, [Kl + S.K_DELTA] * L
tr = S.truth_from(sim); a = np.asarray(sim["a"], float).reshape(-1)
mc = {"k": k, "k_l_list": kl, "include_view_factors": True, "dense_model": False, "shared_column_shrinkage": False}
seed = rep * 100 + 1
init = S.random_start([t for t in tr_sub.tensors[1:-1]], k, kl, seed)
pyro.clear_param_store(); pyro.set_rng_seed(seed); torch.manual_seed(seed)
tc = {"eta": 0.3, "t": 0.005, "delta": 1e-16, "warmup_epochs": 5, "num_particles": 1, "minibatch_size": 50, "min_epochs": 75, "max_epochs": 75}
model, h, _ = train_model(mc, tc, tr_sub, model_type="viper", opt="adagrad", write=False, init_values=init)
rows, ep = [], 75
while True:
    fit = idd.fit_loadings(pyro.get_param_store(), L, k)
    for l in range(L):
        Lw, Gw = idd.whiten(fit["Lambda"][l], fit["inv_psi"][l]), idd.whiten(fit["Gamma"][l], fit["inv_psi"][l])
        u = tr["Lambda"][l] @ a; uh = u / np.linalg.norm(u)
        uw = idd.whiten(uh[:, None], fit["inv_psi"][l]).ravel(); uw /= np.linalg.norm(uw)
        for j in range(k):
            rows.append(dict(epoch=ep, view=l + 1, block="shared", col=j, strength=float((Lw[:, j] ** 2).sum()),
                             along_u=float((uw @ Lw[:, j]) ** 2), beta=float(fit["beta"][j]), E_tau=float(fit["tau_shared"][l][j])))
        for j in range(kl[l]):
            rows.append(dict(epoch=ep, view=l + 1, block="specific", col=j, strength=float((Gw[:, j] ** 2).sum()),
                             along_u=float((uw @ Gw[:, j]) ** 2), beta=np.nan, E_tau=float(fit["tau_specific"][l][j])))
    if ep >= 1200: break
    h.do_inference(train_dataset=tr_sub, min_epochs=75, epochs=75, minibatch_flag=True, minibatch_size=50, variational_diff_func=np.mean, verbose=False)
    ep += 75
pd.DataFrame(rows).to_csv(sys.argv[1], index=False); print("done")
