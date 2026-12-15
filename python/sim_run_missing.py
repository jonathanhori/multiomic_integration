"""
Missing-data study for VIPER-Shared, Gaussian outcome (docs/viper_shared_extensions_design.md
§3; design settled 2026-12-08), for the Hoffman2 cluster (cluster/submit_missing.slurm) or
locally. The right-censored (log-normal AFT) arm is sim_run_missing_survival.py, with the
same mechanisms and cells.

Real-data framing: view 1 = genomics, always observed; view 2 = methylation, view 3 =
proteomics, with missing entries and/or whole views missing. Missingness never depends on
y; MAR mechanisms are driven by a score from the sample's genomics (python/missingness.py:
"risk" score aligned with the outcome-relevant factor, "purity" score with a nuisance one).

Data: the m = 1 single-factor design of the extension studies (rescale_to_target = TRUE,
beta = +-1, sigma_y^2 = 0.5, K_nuis = 4, L = 3 views of P / 3), complete, with missingness
applied afterwards (so the complete data are the reference):
  signal "all"    relevant-factor support over all three views:
                  sim/data/multi_view_shared_multifactor/single_factor/ (generate_multifactor_data.R --single)
  signal "view3"  support in view 3 only (proteomics, the view that goes missing):
                  sim/data/multi_view_shared_missing/signal_view3/ (R/generate_missing_data.R).
                  DEFERRED 2026-12-10: not in the grid (SIGNALS below); the data and loader
                  stay for when it returns (as the multi-factor study's view-restricted
                  scenario C, or here). The risk driver is identically 0 for these data
                  (genomics carries no outcome information), so mar_risk would need another
                  driver.
Factor settings (added 2026-12-14; the arms of the controlled study, omega_2 = 0.5):
  signal "two"    two_factor: a strong relevant factor (g_1 = 10 sqrt(gamma)) and the weak one
                  (g_2 = c sqrt(gamma)), half the signal each:
                  sim/data/multi_view_shared_multifactor/two_factor/ (generate_multifactor_data.R)
  signal "hpve"   high_pve: the weak factor plus a predictive factor as large as the nuisance
                  factors, half the signal each:
                  sim/data/multi_view_shared_multifactor/high_pve/ (... --highpve)
  Every scenario level runs for each (task ids 385-768 two, 769-1152 hpve, after the
  original 384). The risk driver is the genomics predictor of the whole linear predictor
  z'beta (both predictive factors); the purity driver picks among the beta = 0 nuisance
  factors. kappa2_rel is the weak (c-controlled) factor's recovery in every arm.
Cells: n {100, 200, 500} x P {600, 3000} x c {1, 3, 5, 10} (24; c = 5 added 2026-12-10, between
MOFA's miss at c = 3 and find at c = 10), reps 1-10, test sets of 100.

Scenarios (16 levels x 24 cells = 384 tasks):
  M0  complete data: the complete-data reference for every masked
      dataset (same replicate, same complete data). Also scores M4.
  M4  test-time missing view (inside M0, no new training): the complete-data fits predict
      test samples missing view 2, view 3 or both; test_pattern no_view2 / no_view3 /
      no_view23 (other rows: "complete" in M0, "same_as_train" elsewhere). viper_meanimp
      there is the complete-data fit with the missing view filled by the training means
      (the existing pipeline), local inference without masks.
  M2  missing entries in views 2-3, MAR on the genomics score, per-feature Beta rates;
      pi {0.1, 0.3, 0.5} x driver {risk, purity}; signal all
  M3  whole views 2 / 3 missing: random, monotone, mar_risk; rho {0.2, 0.4}; signal all
  M5  M2 (pi 0.1, risk) + M3 random (rho 0.2): TCGA-like mix; signal all
  M6  MNAR sensitivity: proteomics detection limit, pi 0.3, pure and with one third
      random; signal all
Training and test sets get the same mechanism (same weights and calibration).

VIPER uses the package defaults throughout (run_methods.with_defaults, empty train_config;
MGP, k = 15, pyro seed = rep, local-inference defaults), with the masked likelihood.

Methods (rows):
  oracle             pattern-specific Bayes predictor E[y | x_O] (true parameters)
  viper_local        VIPER, masked likelihood; local-inference test scores (primary VIPER row)
  viper_cf           the same fit, closed-form per-pattern test scores (check)
  viper_scores_ols   OLS of y on VIPER's closed-form training scores
  viper_cc           VIPER on complete cases (samples with every view; M3 only),
                     local inference on the masked test set
  viper_meanimp      the existing pipeline: missing entries filled with the training means
                     before centring, VIPER without masks, local inference on the
                     mean-imputed test set (masked scenarios and M4)
  svdimp_pca5_ols, svdimp_pca15_ols
                     iterative rank-15 SVD imputation, PCA, OLS; test scores by least
                     squares on each sample's observed entries
  ridge_meanimp      ridge (5-fold CV) on the mean-imputed stacked views
  mofa_meanimp       MOFA2 on mean-imputed data (no NA; masked scenarios), test factors by
                     projecting the mean-imputed test views; in M4 the complete-data MOFA fit
                     with the missing view set to 0 (its training mean)
  mofa               MOFA2 (15 factors, NA passed through), OLS of y on the training
                     factors; test factors by least squares on the observed entries

Metrics: outcome_mse (test MSE, standardised y, on the test set with its missingness;
primary), outcome_mse_ctest (on the complete test set: the cost of missing training
data alone; viper_local's from a second local inference on the complete test set),
R_star_O_std / R_star_std (mean pattern-specific oracle risk / complete-data oracle risk,
standardised scale), imp_rmse (RMSE of the imputed missing training entries, standardised
scale, truth known; viper_local: training scores x loadings; svdimp_*; mofa; viper_meanimp: 0),
kappa2_rel (direction recovery of the relevant factor), cov_frob (implied-covariance
error), cov95 / width95 / iscore95 (VIPER rows), runtime (fit + own prediction step),
observed fractions and the number of complete training samples.

Output: sim/results/missing_study/scores/<cond>.csv (one file per task; resumable by rep),
models/, mofa/.

usage (from python/):
  python sim_run_missing.py --list
  OMP_NUM_THREADS=2 python sim_run_missing.py --task-id 5 [--reps 1]
"""
import argparse, contextlib, os, shutil, subprocess, sys, tempfile, time, warnings
import numpy as np, pandas as pd
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MF = os.path.join(ROOT, "sim", "data", "multi_view_shared_multifactor")
# signal -> (data root, file prefix, omega_2 directory suffix, generator script + flags)
DATA = {"all": (os.path.join(_MF, "single_factor"), "singlefactor", None, ("generate_multifactor_data.R", ["--single"])),
        "view3": (os.path.join(ROOT, "sim", "data", "multi_view_shared_missing", "signal_view3"), "view3", None,
                  ("generate_missing_data.R", [])),
        "two": (os.path.join(_MF, "two_factor"), "twofactor", 0.5, ("generate_multifactor_data.R", [])),
        "hpve": (os.path.join(_MF, "high_pve"), "highpve", 0.5, ("generate_multifactor_data.R", ["--highpve"]))}
ARMS = ("two", "hpve")    # factor settings beyond the single-factor "all" (2026-12-14)
OUT = os.path.join(ROOT, "sim", "results", "missing_study")
FIT_MOFA = os.path.join(ROOT, "analysis", "tcga_coadread", "fit_mofa.R")
K_FIT = 15
REPS = tuple(range(1, 11))
RIDGE_ALPHAS = np.logspace(-2, 5, 30)        # as misaligned_baselines
# M4, test-time missing view (scored in the M0 tasks): views missing for every test sample
TEST_PATTERNS = {"no_view2": (1,), "no_view3": (2,), "no_view23": (1, 2)}
CELLS = [(n, P, c) for n in (100, 200, 500) for P in (600, 3000) for c in (1, 3, 5, 10)]   # c = 5 added 2026-12-10
BLOCK_MECHS = ("random", "monotone", "mar_risk")     # complete-case VIPER is fitted for these only
SIGNALS = ("all",)    # "view3" deferred 2026-12-10 (see the module docstring)
SCEN = ([("M0", s, "none", None) for s in SIGNALS]
        + [("M2", "all", "entry_mar", (pi, drv)) for pi in (0.1, 0.3, 0.5) for drv in ("risk", "purity")]
        + [("M3", s, m, r) for s in SIGNALS for m in BLOCK_MECHS for r in (0.2, 0.4)]
        + [("M5", "all", "combined", None)]
        + [("M6", "all", "detect", (0.3, sh)) for sh in (0.0, 1 / 3)])


def level_name(mech, level):
    if mech == "none":
        return "complete"
    if mech == "entry_mar":
        return f"pi{level[0]:g}{level[1]}"
    if mech == "combined":
        return "combined"
    if mech == "detect":
        return f"detect{level[0]:g}mcar{level[1]:.2f}"
    return f"{mech}{level:g}"


def base_name(n, P, c):
    return f"n{n}_P{P}_c{c:g}"


def cond_name(scen, sig, mech, level, n, P, c):
    return f"{scen}_{sig}_{level_name(mech, level)}_{base_name(n, P, c)}"


def tasks():
    t = [(s, cell) for s in SCEN for cell in CELLS]
    for arm in ARMS:          # appended: the original 384 task ids are unchanged
        t += [((sc, arm if sig == "all" else sig, m, lv), cell) for sc, sig, m, lv in SCEN for cell in CELLS]
    return t


def data_dir(sig, n, P, c):
    w = DATA[sig][2]
    return base_name(n, P, c) + ("" if w is None else f"_w{w:g}")


def strength_order(tr, rel):
    """(strongest, weakest) outcome-relevant column by the true strength g_k = sum over
    views of sum_j lambda_jk^2 / psi_j; a tie (two-factor at c = 10) by position."""
    psi = tr["psi"] if isinstance(tr["psi"], list) else [tr["psi"]] * len(tr["Lambda_l"])
    g = sum(((Lm.double() ** 2) / p.double().reshape(-1, 1)).sum(0) for Lm, p in zip(tr["Lambda_l"], psi))
    srt = sorted(rel, key=lambda k: float(g[k]))
    if float(g[srt[-1]]) <= 1.01 * float(g[srt[0]]):
        return rel[0], rel[-1]
    return srt[-1], srt[0]


def load(sig, n, P, c, rep):
    from run_methods import load_rds
    root, prefix = DATA[sig][:2]
    cond = data_dir(sig, n, P, c)
    f = f"sim_data_{prefix}_{cond}_rep{rep}.rds"
    return load_rds(os.path.join(root, "train", cond, f)), load_rds(os.path.join(root, "test", cond, f))


@contextlib.contextmanager
def cell_lock(name, stale=3 * 3600):
    """Directory lock around data generation: the 16 scenario tasks of a cell share its
    complete data, and on the cluster several may start at once. os.mkdir is atomic on
    shared file systems (flock may not be); a lock older than `stale` seconds (a killed
    task) is taken over."""
    d = os.path.join(ROOT, "sim", "data", ".locks", name)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    while True:
        try:
            os.mkdir(d)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(d) > stale:
                    os.rmdir(d)
                    continue
            except OSError:
                continue
            time.sleep(10)
    try:
        yield
    finally:
        try:
            os.rmdir(d)
        except OSError:
            pass


def generate(sig, n, P, c, reps):
    root, prefix, w, (script, extra) = DATA[sig]
    cond = data_dir(sig, n, P, c)
    if all(os.path.exists(os.path.join(root, "test", cond, f"sim_data_{prefix}_{cond}_rep{r}.rds")) for r in reps):
        return
    only = f"{n},{P},{c:g}" + ("" if w is None else f",{w:g}")
    subprocess.run(["Rscript", os.path.join(ROOT, "R", script)] + extra +
                   ["--only", only, "--reps", ",".join(map(str, reps))], check=True, stdout=subprocess.DEVNULL)


def uq(y, mu, var):
    from scipy import stats
    sd = np.sqrt(var); q = stats.norm.ppf(0.975)
    lo, hi = mu - q * sd, mu + q * sd
    return {"cov95": float(np.mean((y >= lo) & (y <= hi))), "width95": float(np.mean(hi - lo)),
            "iscore95": float(np.mean((hi - lo) + 40 * (lo - y) * (y < lo) + 40 * (y - hi) * (y > hi)))}


def _posterior_scores(X, O, V, mu, prior_var, noise_var):
    """Posterior mean of s in x = mu + V s + e, s ~ N(0, diag(prior_var)), e ~ N(0, noise_var I),
    from each sample's observed entries."""
    Xc = X - (0 if mu is None else mu)
    W = O.astype(float) / noise_var
    A = np.einsum("ij,jk,jm->ikm", W, V, V) + np.diag(1.0 / np.asarray(prior_var))
    h = (W * np.where(O, Xc, 0.0)) @ V
    return np.linalg.solve(A, h[..., None])[..., 0]


def pca_scores(X, O, pca, noise_var):
    """PCA test scores with missing entries. Fully observed samples: pca.transform (as in
    the earlier studies). Others: the missing entries are imputed by their probabilistic-PCA
    conditional mean given the observed ones (prior variances explained_variance_ -
    noise_var, noise variance noise_var), then projected. A plain least-squares projection
    on the observed entries is unstable when a component loads mostly on missing views."""
    V = pca.components_.T
    T = pca.transform(np.where(O, X, pca.mean_[None, :]))
    inc = ~O.all(1)
    if inc.any():
        lam = np.clip(pca.explained_variance_ - noise_var, 1e-6, None)
        s = _posterior_scores(X[inc], O[inc], V, pca.mean_, lam, noise_var)
        Xh = np.where(O[inc], X[inc], pca.mean_[None, :] + s @ V.T)
        T[inc] = pca.transform(Xh)
    return T


def pca_noise_var(Xfull, pca):
    """Probabilistic-PCA noise variance: mean of the discarded eigenvalues."""
    k = pca.n_components_
    return float(max((Xfull.var(0, ddof=1).sum() - pca.explained_variance_.sum()) / (Xfull.shape[1] - k), 1e-6))


def mofa_scores(X, O, W, noise_var):
    """MOFA test factors. Fully observed samples: X W (W^T W)^{-1}, the projection of
    R/mofa_run.R. Others: posterior mean given the observed entries under z ~ N(0, I) and
    noise variance noise_var (from the training residuals), which stays bounded when a
    factor loads only on missing views."""
    Z = X @ W @ np.linalg.inv(W.T @ W)
    inc = ~O.all(1)
    if inc.any():
        Z[inc] = _posterior_scores(X[inc], O[inc], W, None, np.ones(W.shape[1]), noise_var)
    return Z


def mofa_noise_var(Xs, Os, Z, W):
    """Mean squared residual of the MOFA reconstruction over the observed training entries."""
    R = Xs - Z @ W.T
    return float(max(np.mean(R[Os] ** 2), 1e-6))


def fit_mofa_na(X_tr_list, M_tr_list, y_tr, out_npz, threads=2, seed=123):
    """MOFA2 on the standardised training views with missing entries passed as NA
    (fit_mofa.R; MOFA handles NA natively). Saves Z_train, weights_view<l> and the fit
    time. The test views given to R are zeros (fit_mofa.R projects them; unused here)."""
    work = tempfile.mkdtemp(prefix="mofa_miss_")
    try:
        for l, (X, M) in enumerate(zip(X_tr_list, M_tr_list), 1):
            A = np.where(M, X, np.nan) if M is not None else X
            pd.DataFrame(A).to_csv(os.path.join(work, f"x_train_view{l}.csv"), header=False, index=False, na_rep="NA")
            np.savetxt(os.path.join(work, f"x_test_view{l}.csv"), np.zeros((2, X.shape[1])), delimiter=",")
        np.savetxt(os.path.join(work, "y_train.csv"), y_tr, delimiter=",")
        env = {**os.environ, **{v: str(threads) for v in
               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
        for attempt in range(1, 4):       # intermittent failures on Hoffman2 (controlled_scoring.fit_mofa)
            res = subprocess.run(["Rscript", FIT_MOFA, work, str(len(X_tr_list)), str(K_FIT), str(seed)], env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0:
                break
            print(f"fit_mofa.R attempt {attempt} exited {res.returncode}:\n{res.stderr[-3000:]}", file=sys.stderr, flush=True)
            time.sleep(30 * attempt)
        else:
            raise RuntimeError("fit_mofa.R failed 3 times (R errors above)")
        read = lambda f: pd.read_csv(os.path.join(work, f)).values
        W = [read(f"mofa_weights_view{l}.csv") for l in range(1, len(X_tr_list) + 1)]
        runtime = float(open(os.path.join(work, "mofa_runtime.txt")).read())
        np.savez(out_npz, Z_train=read("mofa_z_train.csv"), runtime=runtime,
                 **{f"weights_view{l}": w for l, w in enumerate(W)})
    finally:
        shutil.rmtree(work, ignore_errors=True)


def mean_fill(trm, tem):
    """Mean-imputed copies of the training / test dicts (training means, raw scale).

    Features observed in fewer than 2 training samples or with zero observed variance
    are dropped: at high entry missingness (M2, pi = 0.5) some features are unobserved or
    constant in training, and mean-filling them gives a zero-sd column (NaN after
    standardisation). Every task without such features is processed exactly as before."""
    import torch
    tr_out, te_out = [], []
    for x, xt in zip(trm["X_l"], tem["X_l"]):
        obs = ~torch.isnan(x); n_obs = obs.sum(0); m = torch.nanmean(x, 0)
        var = torch.where(obs, (x - m) ** 2, torch.zeros_like(x)).sum(0) / (n_obs - 1).clamp(min=1)
        f = (n_obs >= 2) & (var > 0)
        m = m[f]
        tr_out.append(torch.where(torch.isnan(x[:, f]), m.expand(x.shape[0], -1), x[:, f]))
        te_out.append(torch.where(torch.isnan(xt[:, f]), m.expand(xt.shape[0], -1), xt[:, f]))
    return {**trm, "X_l": tr_out}, {**tem, "X_l": te_out}


def _fit_viper(sub, rep, k=K_FIT, **model_config):
    """VIPER-Shared with the package defaults (MGP, pyro seed = rep); model_config extras,
    e.g. outcome="lognormal_aft"."""
    import pyro
    from run_methods import train_model
    pyro.clear_param_store(); pyro.set_rng_seed(rep)
    t0 = time.time()
    model, _, _ = train_model({"k": k, "dense_model": False, **model_config}, {}, sub, None,
                              model_type="shared", write=False)
    return model, time.time() - t0


def _local(model, stem, subset, rep):
    """Local inference with the package defaults from the saved training store; returns
    (score means, sds, local time, local epochs)."""
    import torch, pyro
    from run_methods import train_model_locally
    from constants import Params
    pyro.clear_param_store(); pyro.get_param_store().load(stem + "_paramstore.pth"); torch.manual_seed(rep)
    model.local_epochs = 0
    model, _, st = train_model_locally(model, {}, subset, model_type="shared")
    ps = pyro.get_param_store()
    out = (ps[Params.loc_Z_pred].detach().double(), ps[Params.scale_Z_pred].detach().double(),
           float(st["inference_time"]), model.local_epochs)
    pyro.clear_param_store()
    return out


def _local_pred(mom, m, s):
    mb, s2b = mom["m_beta"], mom["s2_beta"]
    return (m @ mb).numpy(), (mom["E_sigma2_y"] + (s ** 2 * (mb ** 2 + s2b)).sum(1) + (m ** 2 * s2b).sum(1)).numpy()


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
    from sklearn.linear_model import RidgeCV
    import risk_metrics as rm

    (scen, sig, mech, level), (n, P, c) = task
    cond = cond_name(scen, sig, mech, level, n, P, c)
    masked = mech != "none"
    for d in ("models", "mofa", "scores"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    tr, te = load(sig, n, P, c, rep)
    if masked:
        trm, tem, info = apply_missingness(tr, te, mech, level, f"{sig}_{base_name(n, P, c)}", rep)
    else:
        trm, tem = tr, te
        info = {"obs_frac_train": 1.0, "obs_frac_test": 1.0, "obs_frac_train_v23": 1.0,
                "obs_frac_test_v23": 1.0, "n_complete_train": n}
    sub, tsub, dp = process_data(trm, tem, model_type="shared")
    L = dp["L"]
    filt, means, sds = dp["X_l_list_column_filters"], dp["X_l_mean_list"], dp["X_l_sd_list"]
    Xtr = [x.double() for x in dp["train_X_l_list_clean"]]; Xte = [x.double() for x in dp["test_X_l_list_clean"]]
    Mtr, Mte = dp["train_mask_list"], dp["test_mask_list"]
    # complete data on the same columns and standardisation (truth for imputation, complete test set)
    std = lambda X: [((x.double()[:, f] - m.double()) / s.double()) for x, f, m, s in zip(X, filt, means, sds)]
    Xc_tr, Xc_te = std(tr["X_l"]), std(te["X_l"])
    y_tr = dp["train_y_clean"].double().reshape(-1).numpy(); y_te = dp["test_y_clean"].double().reshape(-1).numpy()
    y_raw = tr["y"].double().reshape(-1); ym, ysd = float(y_raw.mean()), float(y_raw.std())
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
           "n": n, "P_grid": P, "c": c, "rep": rep, "g_true": float(np.atleast_1d(tr["g_true"].double().numpy())[-1]),
           "P_kept": int(sum(sizes)), "R_star_std": orc["R_star"] / ysd ** 2,
           **{k: v for k, v in info.items() if not k.endswith("_masks")},
           "test_pattern": "same_as_train" if masked else "complete"}
    rows = []

    def add(method, pred, pred_ctest=None, **extra):
        r = {**key, "method": method, "outcome_mse": float(np.mean((np.asarray(pred) - y_te) ** 2))}
        if pred_ctest is not None:
            r["outcome_mse_ctest"] = float(np.mean((np.asarray(pred_ctest) - y_te) ** 2))
        r.update(extra)
        rows.append(r)

    # Oracle: pattern-specific Bayes predictor; complete-data b*^T x on the complete test set
    Xraw_te = [x.double() for x in tem["X_l"]]
    om = rm.oracle_masked(theta, Xraw_te, [~torch.isnan(x) for x in Xraw_te])
    b_star = torch.cat([b.reshape(-1) for b in orc["b_star"]])
    yc = torch.cat([x.double() for x in te["X_l"]], 1) @ b_star
    key["R_star_O_std"] = float(om["R_star_O"].mean()) / ysd ** 2
    add("oracle", (om["yhat"].numpy() - ym) / ysd, (yc.numpy() - ym) / ysd, R_star_O_std=key["R_star_O_std"])

    # VIPER with the masked likelihood
    stem = os.path.join(OUT, "models", f"{cond}_rep{rep}")
    model, fit_time = _fit_viper(sub, rep)
    store = pyro.get_param_store(); store.save(stem + "_paramstore.pth")
    Zm = store[Params.loc_Z].detach().double(); Sz = store[Params.scale_Z].detach().double()
    Lam = [store[Params.loc_Lambda_l.format(l=l)].detach().double().squeeze() for l in range(L)]
    viper_imp = imp_rmse((Zm @ torch.cat(Lam, 0).T).numpy())
    Sigma_Z = (Zm.T @ Zm + torch.diag((Sz ** 2).sum(0))) / Zm.shape[0]
    cov_v = float(implied_cov_errors(Lam, Sigma_Z, dp).cov_frob.mean())
    mom = load_guide_moments(stem + "_paramstore.pth", L)
    cf_tr = closed_form_scores(mom, Xtr, mask_list=Mtr)
    cf_te = closed_form_scores(mom, Xte, mask_list=Mte)
    cf_cte = closed_form_scores(mom, Xc_te)
    k2_v = kappa(mom["M"])
    vbase = {"stop_epoch": model.total_epochs, "fit_time": fit_time, "kappa2_rel": k2_v, "cov_frob": cov_v}
    m_loc, s_loc, lt, le = _local(model, stem, tsub, rep)
    yl, vl = _local_pred(mom, m_loc, s_loc)
    if masked:
        csub = TensorDataset(torch.arange(len(y_te)), *[x.float() for x in Xc_te], dp["test_y_clean"])
        csub.obs_mask_list = None
        mc, sc, lt_c, _ = _local(model, stem, csub, rep)
        yl_c = _local_pred(mom, mc, sc)[0]
    else:
        yl_c, lt_c = yl, 0.0
    add("viper_local", yl, yl_c, **uq(y_te, yl, vl), **vbase, imp_rmse=viper_imp,
        local_time=lt, local_epochs=le, local_time_ctest=lt_c, runtime=fit_time + lt)
    add("viper_cf", cf_te["yhat"].numpy(), cf_cte["yhat"].numpy(),
        **uq(y_te, cf_te["yhat"].numpy(), cf_te["pred_var"].numpy()), **vbase, runtime=fit_time)
    t0 = time.time()
    D = np.column_stack([np.ones(n), cf_tr["m_z"].numpy()])
    bo_v, *_ = np.linalg.lstsq(D, y_tr, rcond=None)
    add("viper_scores_ols", bo_v[0] + cf_te["m_z"].numpy() @ bo_v[1:], bo_v[0] + cf_cte["m_z"].numpy() @ bo_v[1:],
        **vbase, runtime=fit_time + time.time() - t0)

    if masked:
        # VIPER on complete cases (blockwise mechanisms only: with missing entries in
        # views 2-3 essentially no sample, and at small n no feature, is complete)
        if mech in BLOCK_MECHS:
            keep_r = ~torch.stack([torch.isnan(x).any(1) for x in trm["X_l"]], 1).any(1)
            tr_cc = {"X_l": [x[keep_r] for x in trm["X_l"]], "y": trm["y"][keep_r], "K": tr["K"], "Z": None}
            te_cc = {"X_l": tem["X_l"], "y": tem["y"], "K": tr["K"], "Z": None}
            n_cc, cc_info = int(keep_r.sum()), {"cc_views": len(trm["X_l"])}
            cc_info["n_cc"] = n_cc
        if mech in BLOCK_MECHS and n_cc >= 10:
            sub_cc, tsub_cc, _ = process_data(tr_cc, te_cc, model_type="shared")
            k_cc = min(K_FIT, n_cc)
            m_cc, ft = _fit_viper(sub_cc, rep, k=k_cc)
            st_cc = stem + "_cc"; pyro.get_param_store().save(st_cc + "_paramstore.pth")
            mom_cc = load_guide_moments(st_cc + "_paramstore.pth", len(tr_cc["X_l"]))
            a, s_, lt2, _ = _local(m_cc, st_cc, tsub_cc, rep)
            yc_, vc_ = _local_pred(mom_cc, a, s_)
            add("viper_cc", yc_, None, **uq(y_te, yc_, vc_), **cc_info, k_fit=k_cc, stop_epoch=m_cc.total_epochs,
                fit_time=ft, runtime=ft + lt2)
        elif mech in BLOCK_MECHS:
            rows.append({**key, "method": "viper_cc", **cc_info, "fit_error": "fewer than 10 complete cases"})

        # VIPER on mean-imputed data (training means, raw scale)
        sub_mi, tsub_mi, _ = process_data(*mean_fill(trm, tem), model_type="shared")
        m_mi, ft = _fit_viper(sub_mi, rep)
        st_mi = stem + "_meanimp"; pyro.get_param_store().save(st_mi + "_paramstore.pth")
        mom_mi = load_guide_moments(st_mi + "_paramstore.pth", L)
        a, s_, lt2, _ = _local(m_mi, st_mi, tsub_mi, rep)
        ymi, vmi = _local_pred(mom_mi, a, s_)
        add("viper_meanimp", ymi, None, **uq(y_te, ymi, vmi), imp_rmse=imp_rmse(np.zeros_like(Xs_tr)),
            stop_epoch=m_mi.total_epochs, fit_time=ft, runtime=ft + lt2)

    # Iterative-SVD imputation + PCA + OLS
    t0 = time.time()
    Ximp = impute_svd(torch.as_tensor(Xs_tr), torch.as_tensor(Os_tr), K_FIT).numpy() if masked else Xs_tr
    t_imp = time.time() - t0
    pcas = {}
    for kc in (5, 15):
        t0 = time.time()
        pca = pcas[kc] = PCA(n_components=kc, random_state=0).fit(Ximp)
        V = pca.components_.T
        T_tr = pca.transform(Ximp)
        s2n_pca = pca_noise_var(Ximp, pca)
        T_te = pca_scores(Xs_te, Os_te, pca, s2n_pca)
        bo, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), T_tr]), y_tr, rcond=None)
        pcas[kc] = (pca, bo, s2n_pca)
        extra = {"kappa2_rel": kappa(split(V))}
        if kc == 15:
            s2n = (Ximp.var(0, ddof=1).sum() - pca.explained_variance_.sum()) / (Ximp.shape[1] - kc)
            Wp = V * np.sqrt(np.clip(pca.explained_variance_ - s2n, 0, None))
            extra["cov_frob"] = float(implied_cov_errors(split(Wp), None, dp).cov_frob.mean())
            extra["imp_rmse"] = imp_rmse(Ximp)
        add(f"svdimp_pca{kc}_ols", bo[0] + T_te @ bo[1:], bo[0] + pca.transform(Xcs_te) @ bo[1:],
            runtime=t_imp + time.time() - t0, **extra)

    # Ridge on the mean-imputed (0 on the standardised scale) stacked views
    t0 = time.time()
    rg = RidgeCV(alphas=RIDGE_ALPHAS, cv=5).fit(Xs_tr, y_tr)
    add("ridge_meanimp", rg.predict(Xs_te), rg.predict(Xcs_te), ridge_alpha=float(rg.alpha_), runtime=time.time() - t0)

    # MOFA2 with NA
    mofa_npz = os.path.join(OUT, "mofa", f"mofa_{cond}_rep{rep}.npz")
    if not os.path.exists(mofa_npz):
        fit_mofa_na([x.numpy() for x in Xtr], [m.numpy() for m in Mtr] if masked else [None] * L, y_tr, mofa_npz)
    d = np.load(mofa_npz); Zt = d["Z_train"]; W = [d[f"weights_view{l}"] for l in range(L)]
    Wc = np.vstack(W)
    t0 = time.time()
    cm, *_ = np.linalg.lstsq(Zt, y_tr, rcond=None)        # no intercept (y centred), as fit_mofa.R
    s2m = mofa_noise_var(Xs_tr, Os_tr, Zt, Wc)
    Z_te = mofa_scores(Xs_te, Os_te, Wc, s2m)
    Z_cte = Xcs_te @ Wc @ np.linalg.inv(Wc.T @ Wc)
    add("mofa", Z_te @ cm, Z_cte @ cm, kappa2_rel=kappa([torch.as_tensor(w) for w in W]),
        cov_frob=float(implied_cov_errors([torch.as_tensor(w) for w in W], torch.as_tensor(Zt.T @ Zt / n), dp).cov_frob.mean()),
        imp_rmse=imp_rmse(Zt @ Wc.T), mofa_factors=Wc.shape[1], mofa_fit_time=float(d["runtime"]),
        runtime=float(d["runtime"]) + time.time() - t0)
    proj = lambda X, W_: X @ W_ @ np.linalg.inv(W_.T @ W_)
    if masked:
        # MOFA2 on mean-imputed data (missing entries = training mean, i.e. 0 on the standardised
        # scale; no NA), test factors by the usual projection of the mean-imputed test views
        mofa_mi_npz = os.path.join(OUT, "mofa", f"mofa_meanimp_{cond}_rep{rep}.npz")
        if not os.path.exists(mofa_mi_npz):
            fit_mofa_na([x.numpy() for x in Xtr], [None] * L, y_tr, mofa_mi_npz)
        d2 = np.load(mofa_mi_npz); Zt2 = d2["Z_train"]; W2 = [d2[f"weights_view{l}"] for l in range(L)]
        Wc2 = np.vstack(W2)
        t0 = time.time()
        cm2, *_ = np.linalg.lstsq(Zt2, y_tr, rcond=None)
        add("mofa_meanimp", proj(Xs_te, Wc2) @ cm2, proj(Xcs_te, Wc2) @ cm2, kappa2_rel=kappa([torch.as_tensor(w) for w in W2]),
            cov_frob=float(implied_cov_errors([torch.as_tensor(w) for w in W2], torch.as_tensor(Zt2.T @ Zt2 / n), dp).cov_frob.mean()),
            imp_rmse=imp_rmse(Zt2 @ Wc2.T), mofa_factors=Wc2.shape[1], mofa_fit_time=float(d2["runtime"]),
            runtime=float(d2["runtime"]) + time.time() - t0)

    # M4, test-time missing view (complete-data tasks only): the fits above, trained on
    # complete data, predict test samples whose view 2, view 3 or both are missing
    # (view 1, genomics, always observed). No new training.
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
            add("oracle", (omp["yhat"].numpy() - ym) / ysd, **tag, R_star_O_std=float(omp["R_star_O"].mean()) / ysd ** 2)
            # VIPER, masked local inference (primary) and closed form
            psub = TensorDataset(torch.arange(len(y_te)), *[x.float() for x in Xp], dp["test_y_clean"])
            psub.obs_mask_list = Mp
            a, s_, lt_p, le_p = _local(model, stem, psub, rep)
            yp, vp = _local_pred(mom, a, s_)
            add("viper_local", yp, **tag, **uq(y_te, yp, vp), **vbase, local_time=lt_p, local_epochs=le_p,
                runtime=fit_time + lt_p)
            cfp = closed_form_scores(mom, Xp, mask_list=Mp)
            add("viper_cf", cfp["yhat"].numpy(), **tag, **uq(y_te, cfp["yhat"].numpy(), cfp["pred_var"].numpy()), **vbase,
                runtime=fit_time)
            add("viper_scores_ols", bo_v[0] + cfp["m_z"].numpy() @ bo_v[1:], **tag, **vbase, runtime=fit_time)
            # the existing pipeline: missing view filled with the training means (0 after
            # standardisation), no mask
            msub = TensorDataset(torch.arange(len(y_te)), *[x.float() for x in Xp], dp["test_y_clean"])
            msub.obs_mask_list = None
            a, s_, lt_m, _ = _local(model, stem, msub, rep)
            ym_, vm_ = _local_pred(mom, a, s_)
            add("viper_meanimp", ym_, **tag, **uq(y_te, ym_, vm_), **vbase, local_time=lt_m, runtime=fit_time + lt_m)
            for kc, (pca, bo, s2n_pca) in pcas.items():
                add(f"svdimp_pca{kc}_ols", bo[0] + pca_scores(Xps, Op, pca, s2n_pca) @ bo[1:], **tag)
            add("ridge_meanimp", rg.predict(Xps), **tag)
            add("mofa", mofa_scores(Xps, Op, Wc, s2m) @ cm, **tag)
            add("mofa_meanimp", proj(Xps, Wc) @ cm, **tag)      # same complete-data fit; missing view = 0
    pyro.clear_param_store()
    return rows


def run_task(task, reps):
    (scen, sig, mech, level), (n, P, c) = task
    with cell_lock(f"gauss_{sig}_{base_name(n, P, c)}"):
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
