"""
Missing-data study for VIPER-Shared, right-censored outcome (log-normal AFT;
docs/viper_shared_extensions_design.md §3 and §4), for the Hoffman2 cluster
(cluster/submit_missing_survival.slurm) or locally. The Gaussian arm is sim_run_missing.py;
this arm uses the same missingness mechanisms (python/missingness.py), scenarios (M0 + M4,
M2, M3, M5, M6), cells (n {100, 200, 500} x P {600, 3000} x c {1, 3, 5, 10}) and task
numbering (384 tasks), with survival data:
  signal "all"    the survival study's S1 data, log-normal errors, random censoring 0.3
                  (sim/data/multi_view_shared_survival/, R/generate_survival_data.R)
  signal "view3"  the same design with the relevant factor in view 3 only
                  (sim/data/multi_view_shared_missing/signal_view3_surv/,
                  R/generate_missing_data.R --survival); deferred 2026-12-10, not in the
                  grid (sim_run_missing.SIGNALS)
  signal "two"    two_factor arm (added 2026-12-14): the survival study's S5 data (strong +
                  weak factor, omega_2 = 0.5), log-normal errors, random censoring 0.3
  signal "hpve"   high_pve arm (added 2026-12-14): the survival study's S6 data (weak factor
                  + a predictive factor as large as the nuisance factors, omega_2 = 0.5),
                  log-normal errors, random censoring 0.3
  The arms run every scenario level, as task ids 385-768 (two) and 769-1152 (hpve), after
  the original 384 (sim_run_missing.tasks). kappa2_rel is the weak factor's recovery.
Test sets of 200. Censoring is unchanged by the missingness.

VIPER uses the package defaults (empty train_config; MGP, k = 15, pyro seed = rep,
outcome = "lognormal_aft", local-inference defaults) with the masked likelihood.

Methods (rows):
  oracle                   pattern-specific E[log T | x_O] = beta_0 + beta^T E[z | x_O]
                           (true parameters), sd sqrt(R*_O)
  viper_lognormal_local    VIPER log-normal AFT, masked likelihood; local-inference test scores
  viper_lognormal_cf       the same fit, closed-form per-pattern test scores (check)
  viper_cc                 complete cases (samples with every view; M3 only)
  viper_meanimp            the existing pipeline: missing entries filled with the training
                           means before centring, no masks (masked scenarios and M4)
  svdimp_pca5_aft, svdimp_pca15_aft
                           iterative rank-15 SVD imputation, PCA, log-normal AFT (censored-
                           normal MLE); test scores by least squares on the observed entries
  mofa_meanimp_aft         MOFA2 on mean-imputed data (no NA; masked scenarios) + log-normal AFT,
                           test factors by projecting the mean-imputed test views; in M4 the
                           complete-data MOFA fit with the missing view set to 0
  mofa_aft                 MOFA2 (15 factors, NA passed through) + log-normal AFT; test
                           factors by least squares on the observed entries
  coxnet_meanimp           elastic-net Cox on the mean-imputed stacked views (survival
                           metrics only)

Metrics (as sim_run_survival.py): mse_logT (test MSE on the true log T / Var(log T) = 1.5;
primary), mse_logT_ctest (on the complete test set), calib_slope, cov95 / width95,
uno_c, harrell_c, ibs, mean_auc on the censored test data, R_star_rel / R_star_O_rel,
imp_rmse, kappa2_rel, cov_frob, runtime; test_pattern as in sim_run_missing.py.

Output: sim/results/missing_study_survival/scores/<cond>.csv (resumable by rep), models/, mofa/.

usage (from python/):
  python sim_run_missing_survival.py --list
  OMP_NUM_THREADS=2 python sim_run_missing_survival.py --task-id 5 [--reps 1]
"""
import argparse, os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import sim_run_missing as G
from sim_run_missing import (SCEN, CELLS, TEST_PATTERNS, strength_order, BLOCK_MECHS, K_FIT, REPS, base_name, level_name,
                             cond_name, cell_lock, fit_mofa_na, _fit_viper, _local, pca_scores, pca_noise_var,
                             mofa_scores, mofa_noise_var)

ROOT = G.ROOT
OUT = os.path.join(ROOT, "sim", "results", "missing_study_survival")
DATA_ALL = os.path.join(ROOT, "sim", "data", "multi_view_shared_survival")
DATA_V3 = os.path.join(ROOT, "sim", "data", "multi_view_shared_missing", "signal_view3_surv")
VAR_LOGT = 1.5        # signal 1 + sigma_y^2 0.5


def tasks():
    return G.tasks()       # the same task numbering as the Gaussian arm (arms appended)


SURV_SCEN = {"all": "S1", "two": "S5", "hpve": "S6"}   # survival-study scenario of each signal


def _paths(sig, n, P, c, rep):
    if sig in SURV_SCEN:
        cond = f"{SURV_SCEN[sig]}_n{n}_P{P}_c{c:g}_normal_random0.3"
        return DATA_ALL, cond, f"sim_data_surv_{cond}_rep{rep}.rds"
    cond = base_name(n, P, c)
    return DATA_V3, cond, f"sim_data_view3surv_{cond}_rep{rep}.rds"


def load(sig, n, P, c, rep):
    from run_methods import load_rds
    root, cond, f = _paths(sig, n, P, c, rep)
    return load_rds(os.path.join(root, "train", cond, f)), load_rds(os.path.join(root, "test", cond, f))


def generate(sig, n, P, c, reps):
    import subprocess
    if all(os.path.exists(os.path.join(p[0], "test", p[1], p[2])) for p in (_paths(sig, n, P, c, r) for r in reps)):
        return
    if sig in SURV_SCEN:
        cmd = ["Rscript", os.path.join(ROOT, "R", "generate_survival_data.R"), "--only", _paths(sig, n, P, c, 1)[1]]
    else:
        cmd = ["Rscript", os.path.join(ROOT, "R", "generate_missing_data.R"), "--survival", "--only", f"{n},{P},{c:g}"]
    subprocess.run(cmd + ["--reps", ",".join(map(str, reps))], check=True, stdout=subprocess.DEVNULL)


def _np(x):
    return np.asarray(x.detach().cpu().double().numpy() if hasattr(x, "detach") else x, dtype=float).reshape(-1)


def _aft_pred(mom, m, s):
    """Predictive mean / variance of the standardised log time from score means / sds."""
    mb, s2b = mom["m_beta"], mom["s2_beta"]
    mu = mom["m_intercept"] + m @ mb
    var = mom["E_sigma2_y"] + mom["s2_intercept"] + (s ** 2 * (mb ** 2 + s2b)).sum(1) + (m ** 2 * s2b).sum(1)
    return mu.numpy(), var.numpy()


def one(task, rep):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch, pyro
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    from torch.utils.data import TensorDataset
    import multiview_shared  # noqa: F401
    from run_methods import process_data, impute_svd
    from viper_predict import load_guide_moments, closed_form_scores
    from data_utils import implied_cov_errors
    from missingness import apply_missingness
    from constants import Params
    from sklearn.decomposition import PCA
    import risk_metrics as rm
    import survival_metrics as sm

    (scen, sig, mech, level), (n, P, c) = task
    cond = cond_name(scen, sig, mech, level, n, P, c)
    masked = mech != "none"
    for d in ("models", "mofa", "scores"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    tr, te = load(sig, n, P, c, rep)
    if masked:
        trm, tem, info = apply_missingness(tr, te, mech, level, f"surv_{sig}_{base_name(n, P, c)}", rep)
    else:
        trm, tem = tr, te
        info = {"obs_frac_train": 1.0, "obs_frac_test": 1.0, "obs_frac_train_v23": 1.0,
                "obs_frac_test_v23": 1.0, "n_complete_train": n}
    sub, tsub, dp = process_data(trm, tem, model_type="shared", outcome="lognormal_aft")
    L = dp["L"]
    filt, means, sds = dp["X_l_list_column_filters"], dp["X_l_mean_list"], dp["X_l_sd_list"]
    Xtr = [x.double() for x in dp["train_X_l_list_clean"]]; Xte = [x.double() for x in dp["test_X_l_list_clean"]]
    Mtr, Mte = dp["train_mask_list"], dp["test_mask_list"]
    std = lambda X: [((x.double()[:, f] - m.double()) / s.double()) for x, f, m, s in zip(X, filt, means, sds)]
    Xc_tr, Xc_te = std(tr["X_l"]), std(te["X_l"])
    ym, ysd = float(dp["y_mean"]), float(dp["y_sd"])
    y_s = dp["train_y_clean"].double().numpy().reshape(-1)           # standardised log y (training)
    t_tr, e_tr = _np(tr["y"]), _np(tr["event"]).astype(int)
    t_te, e_te = _np(te["y"]), _np(te["event"]).astype(int)
    logT_te, beta0 = _np(te["logT"]), float(_np(tr["beta0"])[0])
    times = sm.eval_times(t_tr, t_te, e_te)
    theta = rm.true_params(tr); orc = rm.oracle(theta)
    rel = [k for k in range(theta["beta"].numel()) if float(theta["beta"][k]) != 0]
    k_rel = strength_order(tr, rel)[1]          # the weak (c-controlled) factor
    sizes = [x.shape[1] for x in Xtr]
    split = lambda A: list(torch.split(torch.as_tensor(np.asarray(A), dtype=torch.float64), sizes))
    cat = lambda xs: torch.cat(xs, 1).numpy()
    Xs_tr, Xs_te, Xcs_tr, Xcs_te = cat(Xtr), cat(Xte), cat(Xc_tr), cat(Xc_te)
    Os_tr = cat(Mtr) if masked else np.ones_like(Xs_tr, bool)
    Os_te = cat(Mte) if masked else np.ones_like(Xs_te, bool)
    imp_rmse = lambda Xhat: float(np.sqrt(np.mean((Xhat[~Os_tr] - Xcs_tr[~Os_tr]) ** 2))) if masked else np.nan
    kappa = lambda load_s: float(rm.kappa2_hat(rm.raw_loadings(load_s, dp), theta)["kappa2_k"][k_rel])

    key = {"cond": cond, "scen": scen, "signal": sig, "mech": mech, "level": level_name(mech, level),
           "pi": level[0] if mech in ("entry_mar", "detect") else np.nan,
           "driver": level[1] if mech == "entry_mar" else ("risk" if mech in ("mar_risk", "combined") else ""),
           "rho": level if mech in BLOCK_MECHS else np.nan,
           "n": n, "P_grid": P, "c": c, "rep": rep, "g_true": float(np.atleast_1d(_np(tr["g_true"]))[-1]),
           "P_kept": int(sum(sizes)), "cens_train": 1 - e_tr.mean(), "cens_test": 1 - e_te.mean(),
           "R_star_rel": float(orc["R_star"]) / VAR_LOGT,
           **{k: v for k, v in info.items() if not k.endswith("_masks")},
           "test_pattern": "same_as_train" if masked else "complete"}
    rows = []

    def add(method, m_raw=None, s_raw=None, m_raw_ctest=None, risk=None, surv=None, **extra):
        """m_raw / s_raw: predictive mean / sd of log T (raw scale); risk: higher = shorter survival."""
        r = {**key, "method": method}
        if m_raw is not None:
            m_raw = np.asarray(m_raw, float)
            r["mse_logT"] = float(np.mean((m_raw - logT_te) ** 2)) / VAR_LOGT
            r["calib_slope"] = float(np.polyfit(m_raw, logT_te, 1)[0])
            risk = -m_raw if risk is None else risk
            if s_raw is not None:
                s_raw = np.broadcast_to(np.asarray(s_raw, float), m_raw.shape)
                lo, hi = m_raw - 1.96 * s_raw, m_raw + 1.96 * s_raw
                r["cov95"] = float(np.mean((logT_te >= lo) & (logT_te <= hi))); r["width95"] = float(np.mean(hi - lo))
                if surv is None and len(times) >= 2:
                    surv = sm.aft_survival(m_raw, s_raw, times)
        if m_raw_ctest is not None:
            r["mse_logT_ctest"] = float(np.mean((np.asarray(m_raw_ctest, float) - logT_te) ** 2)) / VAR_LOGT
        if risk is not None:
            r.update(sm.survival_scores(t_tr, e_tr, t_te, e_te, risk, surv, times))
        r.update(extra)
        rows.append(r)

    # Oracle
    Xraw_te = [x.double() for x in tem["X_l"]]
    om = rm.oracle_masked(theta, Xraw_te, [~torch.isnan(x) for x in Xraw_te])
    b_star = torch.cat([b.reshape(-1) for b in orc["b_star"]])
    m_oc = beta0 + (torch.cat([x.double() for x in te["X_l"]], 1) @ b_star).numpy()
    key["R_star_O_rel"] = float(om["R_star_O"].mean()) / VAR_LOGT
    add("oracle", beta0 + om["yhat"].numpy(), om["R_star_O"].sqrt().numpy(), m_oc)

    # VIPER log-normal AFT with the masked likelihood
    stem = os.path.join(OUT, "models", f"{cond}_rep{rep}")
    model, fit_time = _fit_viper(sub, rep, outcome="lognormal_aft")
    store = pyro.get_param_store(); store.save(stem + "_paramstore.pth")
    Zm = store[Params.loc_Z].detach().double(); Sz = store[Params.scale_Z].detach().double()
    Lam = [store[Params.loc_Lambda_l.format(l=l)].detach().double().squeeze() for l in range(L)]
    viper_imp = imp_rmse((Zm @ torch.cat(Lam, 0).T).numpy())
    Sigma_Z = (Zm.T @ Zm + torch.diag((Sz ** 2).sum(0))) / Zm.shape[0]
    cov_v = float(implied_cov_errors(Lam, Sigma_Z, dp).cov_frob.mean())
    mom = load_guide_moments(stem + "_paramstore.pth", L)
    cf_te = closed_form_scores(mom, Xte, mask_list=Mte)
    cf_cte = closed_form_scores(mom, Xc_te)
    vbase = {"stop_epoch": model.total_epochs, "fit_time": fit_time, "kappa2_rel": kappa(mom["M"]), "cov_frob": cov_v}
    raw = lambda mu: ym + ysd * np.asarray(mu)
    a, s_, lt, le = _local(model, stem, tsub, rep)
    mu, var = _aft_pred(mom, a, s_)
    if masked:
        csub = TensorDataset(torch.arange(len(t_te)), *[x.float() for x in Xc_te], dp["test_event"],
                             dp["test_y_clean"].reshape(-1))
        csub.obs_mask_list = None
        ac, sc, lt_c, _ = _local(model, stem, csub, rep)
        mu_c = _aft_pred(mom, ac, sc)[0]
    else:
        mu_c, lt_c = mu, 0.0
    add("viper_lognormal_local", raw(mu), ysd * np.sqrt(var), raw(mu_c), **vbase, imp_rmse=viper_imp,
        local_time=lt, local_epochs=le, local_time_ctest=lt_c, runtime=fit_time + lt)
    add("viper_lognormal_cf", raw(cf_te["yhat"].numpy()), ysd * cf_te["pred_var"].sqrt().numpy(),
        raw(cf_cte["yhat"].numpy()), **vbase, runtime=fit_time)

    if masked:
        if mech in BLOCK_MECHS:
            keep_r = ~torch.stack([torch.isnan(x).any(1) for x in trm["X_l"]], 1).any(1)
            n_cc = int(keep_r.sum())
            if n_cc >= 10 and int(e_tr[keep_r.numpy()].sum()) >= 5:
                tr_cc = {"X_l": [x[keep_r] for x in trm["X_l"]], "y": trm["y"][keep_r],
                         "event": trm["event"].reshape(-1)[keep_r], "K": tr["K"], "Z": None}
                te_cc = {"X_l": tem["X_l"], "y": tem["y"], "event": tem["event"], "K": tr["K"], "Z": None}
                sub_cc, tsub_cc, dp_cc = process_data(tr_cc, te_cc, model_type="shared", outcome="lognormal_aft")
                k_cc = min(K_FIT, n_cc)
                m_cc, ft = _fit_viper(sub_cc, rep, k=k_cc, outcome="lognormal_aft")
                st_cc = stem + "_cc"; pyro.get_param_store().save(st_cc + "_paramstore.pth")
                mom_cc = load_guide_moments(st_cc + "_paramstore.pth", L)
                a, s_, lt2, _ = _local(m_cc, st_cc, tsub_cc, rep)
                mu2, v2 = _aft_pred(mom_cc, a, s_)
                ymc, ysc = float(dp_cc["y_mean"]), float(dp_cc["y_sd"])
                add("viper_cc", ymc + ysc * mu2, ysc * np.sqrt(v2), n_cc=n_cc, k_fit=k_cc,
                    stop_epoch=m_cc.total_epochs, fit_time=ft, runtime=ft + lt2)
            else:
                rows.append({**key, "method": "viper_cc", "n_cc": n_cc, "fit_error": "too few complete cases or events"})

        mu_raw = [torch.nanmean(x, 0) for x in trm["X_l"]]
        fill = lambda X: [torch.where(torch.isnan(x), m.expand_as(x), x) for x, m in zip(X, mu_raw)]
        sub_mi, tsub_mi, _ = process_data({**trm, "X_l": fill(trm["X_l"])}, {**tem, "X_l": fill(tem["X_l"])},
                                          model_type="shared", outcome="lognormal_aft")
        m_mi, ft = _fit_viper(sub_mi, rep, outcome="lognormal_aft")
        st_mi = stem + "_meanimp"; pyro.get_param_store().save(st_mi + "_paramstore.pth")
        mom_mi = load_guide_moments(st_mi + "_paramstore.pth", L)
        a, s_, lt2, _ = _local(m_mi, st_mi, tsub_mi, rep)
        mu2, v2 = _aft_pred(mom_mi, a, s_)
        add("viper_meanimp", raw(mu2), ysd * np.sqrt(v2), imp_rmse=imp_rmse(np.zeros_like(Xs_tr)),
            stop_epoch=m_mi.total_epochs, fit_time=ft, runtime=ft + lt2)

    # SVD imputation + PCA + log-normal AFT
    t0 = time.time()
    Ximp = impute_svd(torch.as_tensor(Xs_tr), torch.as_tensor(Os_tr), K_FIT).numpy() if masked else Xs_tr
    t_imp = time.time() - t0
    pcas = {}
    for kc in (5, 15):
        t0 = time.time()
        pca = PCA(n_components=kc, random_state=0).fit(Ximp)
        V = pca.components_.T
        coef, sig_ = sm.censored_normal_mle(np.c_[np.ones(n), pca.transform(Ximp)], y_s, e_tr)
        s2n_pca = pca_noise_var(Ximp, pca)
        pcas[kc] = (pca, coef, sig_, s2n_pca)
        T_te = pca_scores(Xs_te, Os_te, pca, s2n_pca)
        extra = {"kappa2_rel": kappa(split(V))}
        if kc == 15:
            extra["imp_rmse"] = imp_rmse(Ximp)
        add(f"svdimp_pca{kc}_aft", raw(coef[0] + T_te @ coef[1:]), ysd * sig_,
            raw(coef[0] + pca.transform(Xcs_te) @ coef[1:]), runtime=t_imp + time.time() - t0, **extra)

    # MOFA2 with NA + log-normal AFT
    mofa_npz = os.path.join(OUT, "mofa", f"mofa_{cond}_rep{rep}.npz")
    if not os.path.exists(mofa_npz):
        fit_mofa_na([x.numpy() for x in Xtr], [m.numpy() for m in Mtr] if masked else [None] * L, y_s, mofa_npz)
    d = np.load(mofa_npz); Zt = d["Z_train"]; W = [d[f"weights_view{l}"] for l in range(L)]
    Wc = np.vstack(W)
    t0 = time.time()
    cm, sig_m = sm.censored_normal_mle(np.c_[np.ones(n), Zt], y_s, e_tr)
    s2m = mofa_noise_var(Xs_tr, Os_tr, Zt, Wc)
    Z_te = mofa_scores(Xs_te, Os_te, Wc, s2m)
    Z_cte = Xcs_te @ Wc @ np.linalg.inv(Wc.T @ Wc)
    add("mofa_aft", raw(cm[0] + Z_te @ cm[1:]), ysd * sig_m, raw(cm[0] + Z_cte @ cm[1:]),
        kappa2_rel=kappa([torch.as_tensor(w) for w in W]), imp_rmse=imp_rmse(Zt @ Wc.T), mofa_factors=Wc.shape[1], mofa_fit_time=float(d["runtime"]),
        cov_frob=float(implied_cov_errors([torch.as_tensor(w) for w in W], torch.as_tensor(Zt.T @ Zt / n), dp).cov_frob.mean()),
        runtime=float(d["runtime"]) + time.time() - t0)
    proj = lambda X, W_: X @ W_ @ np.linalg.inv(W_.T @ W_)
    if masked:
        # MOFA2 on mean-imputed data (0 on the standardised scale; no NA) + log-normal AFT
        mofa_mi_npz = os.path.join(OUT, "mofa", f"mofa_meanimp_{cond}_rep{rep}.npz")
        if not os.path.exists(mofa_mi_npz):
            fit_mofa_na([x.numpy() for x in Xtr], [None] * L, y_s, mofa_mi_npz)
        d2 = np.load(mofa_mi_npz); Zt2 = d2["Z_train"]; W2 = [d2[f"weights_view{l}"] for l in range(L)]
        Wc2 = np.vstack(W2)
        t0 = time.time()
        cm2, sig_m2 = sm.censored_normal_mle(np.c_[np.ones(n), Zt2], y_s, e_tr)
        add("mofa_meanimp_aft", raw(cm2[0] + proj(Xs_te, Wc2) @ cm2[1:]), ysd * sig_m2,
            raw(cm2[0] + proj(Xcs_te, Wc2) @ cm2[1:]), kappa2_rel=kappa([torch.as_tensor(w) for w in W2]),
            imp_rmse=imp_rmse(Zt2 @ Wc2.T), mofa_factors=Wc2.shape[1], mofa_fit_time=float(d2["runtime"]),
            cov_frob=float(implied_cov_errors([torch.as_tensor(w) for w in W2], torch.as_tensor(Zt2.T @ Zt2 / n), dp).cov_frob.mean()),
            runtime=float(d2["runtime"]) + time.time() - t0)

    # Elastic-net Cox on the mean-imputed (0 on the standardised scale) stacked views
    t0 = time.time()
    cn = None
    try:
        cn, alpha = sm.coxnet_cv(Xs_tr, t_tr, e_tr, seed=rep)
        surv = (np.vstack([f(times) for f in cn.predict_survival_function(Xs_te, alpha=alpha)])
                if len(times) >= 2 else None)
        add("coxnet_meanimp", risk=cn.predict(Xs_te, alpha=alpha), surv=surv, coxnet_alpha=alpha,
            runtime=time.time() - t0)
    except Exception as ex:
        add("coxnet_meanimp", fit_error=repr(ex)[:200], runtime=time.time() - t0)

    # M4: test-time missing view, complete-data fits only
    if not masked:
        for pat, gone in TEST_PATTERNS.items():
            Mp = [torch.ones_like(x, dtype=torch.bool) if l not in gone else torch.zeros_like(x, dtype=torch.bool)
                  for l, x in enumerate(Xte)]
            Xp = [torch.where(m, x, torch.zeros((), dtype=x.dtype)) for x, m in zip(Xte, Mp)]
            Op = torch.cat(Mp, 1).numpy(); Xps = cat(Xp)
            tag = {"test_pattern": pat, "obs_frac_test": float(Op.mean()), "obs_frac_test_v23": float(cat(Mp[1:]).mean())}
            omp = rm.oracle_masked(theta, [x.double() for x in te["X_l"]],
                                   [torch.ones(x.shape, dtype=torch.bool) if l not in gone else torch.zeros(x.shape, dtype=torch.bool)
                                    for l, x in enumerate(te["X_l"])])
            add("oracle", beta0 + omp["yhat"].numpy(), omp["R_star_O"].sqrt().numpy(), **tag,
                R_star_O_rel=float(omp["R_star_O"].mean()) / VAR_LOGT)
            psub = TensorDataset(torch.arange(len(t_te)), *[x.float() for x in Xp], dp["test_event"],
                                 dp["test_y_clean"].reshape(-1))
            psub.obs_mask_list = Mp
            a, s_, lt_p, le_p = _local(model, stem, psub, rep)
            mu_p, v_p = _aft_pred(mom, a, s_)
            add("viper_lognormal_local", raw(mu_p), ysd * np.sqrt(v_p), **tag, **vbase, local_time=lt_p,
                local_epochs=le_p, runtime=fit_time + lt_p)
            cfp = closed_form_scores(mom, Xp, mask_list=Mp)
            add("viper_lognormal_cf", raw(cfp["yhat"].numpy()), ysd * cfp["pred_var"].sqrt().numpy(), **tag, **vbase,
                runtime=fit_time)
            msub = TensorDataset(torch.arange(len(t_te)), *[x.float() for x in Xp], dp["test_event"],
                                 dp["test_y_clean"].reshape(-1))
            msub.obs_mask_list = None
            a, s_, lt_m, _ = _local(model, stem, msub, rep)
            mu_m, v_m = _aft_pred(mom, a, s_)
            add("viper_meanimp", raw(mu_m), ysd * np.sqrt(v_m), **tag, **vbase, local_time=lt_m, runtime=fit_time + lt_m)
            for kc, (pca, coef, sig_, s2n_pca) in pcas.items():
                T_p = pca_scores(Xps, Op, pca, s2n_pca)
                add(f"svdimp_pca{kc}_aft", raw(coef[0] + T_p @ coef[1:]), ysd * sig_, **tag)
            add("mofa_aft", raw(cm[0] + mofa_scores(Xps, Op, Wc, s2m) @ cm[1:]), ysd * sig_m, **tag)
            add("mofa_meanimp_aft", raw(cm[0] + proj(Xps, Wc) @ cm[1:]), ysd * sig_m, **tag)
            if cn is not None:
                surv = (np.vstack([f(times) for f in cn.predict_survival_function(Xps, alpha=alpha)])
                        if len(times) >= 2 else None)
                add("coxnet_meanimp", risk=cn.predict(Xps, alpha=alpha), surv=surv, **tag)
    pyro.clear_param_store()
    return rows


def run_task(task, reps):
    (scen, sig, mech, level), (n, P, c) = task
    with cell_lock(f"surv_{sig}_{base_name(n, P, c)}"):
        generate(sig, n, P, c, reps)
    out = os.path.join(OUT, "scores", f"{cond_name(scen, sig, mech, level, n, P, c)}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set(pd.read_csv(out).rep) if os.path.exists(out) else set()
    for rep in reps:
        if rep in done:
            continue
        t0 = time.time()
        new = pd.DataFrame(one(task, rep))
        if os.path.exists(out):
            new = pd.concat([pd.read_csv(out), new], ignore_index=True)
        new.to_csv(out, index=False)
        print(f"{os.path.basename(out)[:-4]} rep {rep}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, help="1-based task index (SLURM_ARRAY_TASK_ID); see --list")
    ap.add_argument("--reps", nargs="*", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    tl = tasks()
    if a.list:
        for i, ((s, sig, m, lv), (n, P, c)) in enumerate(tl, 1):
            print(i, cond_name(s, sig, m, lv, n, P, c))
        print(f"{len(tl)} tasks")
        return
    if a.task_id is None:
        ap.error("give --task-id N (see --list)")
    run_task(tl[a.task_id - 1], a.reps or REPS)


if __name__ == "__main__":
    main()
