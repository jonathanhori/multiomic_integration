"""
Missingness mechanisms for the missing-data study (docs/viper_shared_extensions_design.md
§3; design settled 2026-12-08). Applied in Python to complete simulated datasets (dicts
from run_methods.load_rds; Gaussian or survival outcome), so the complete data stay
available as the reference.

Real-data framing: view 1 = genomics, always fully observed; view 2 = methylation and
view 3 = proteomics may have missing entries and may be missing as whole views.
Missingness never depends on y (y is not observed at test time). Every MAR mechanism is
driven by a score computed from the sample's own view-1 (genomics) data only:

  risk score    s_i = x_i1^T b1, b1 = Psi_1^{-1} Lambda_1 (I + G_1)^{-1} beta,
                G_1 = Lambda_1^T Psi_1^{-1} Lambda_1: the best linear predictor of the
                outcome's linear predictor z^T beta from genomics alone ("aggressive
                tumours give poorer tissue"). Missingness is then correlated with the
                outcome-relevant factor (the hard case for mean imputation / complete cases).
  purity score  s_i = the view-1 posterior mean of the nuisance factor with the largest
                view-1 loading norm, e_k^T (I + G_1)^{-1} Lambda_1^T Psi_1^{-1} x_i1 ("low
                purity, more dropouts"): unrelated to the outcome-relevant factor (the
                generator's supports are disjoint, so G_1 is block diagonal).
Both use the true parameters to pick the weights, but each is a fixed function of the
observed genomics, so P(missing | genomics, y, missing values) = P(missing | genomics):
MAR. Scores are standardised with the training mean / sd; the test set uses the same
weights, standardisation and calibrated intercepts.

Mechanisms (level in parentheses):
  entry_mar (pi, driver)   M2. Entries of views 2-3 missing independently with
        P = sigmoid(logit q_j + B s_i + a): per-feature base rates q_j ~ Beta(K pi,
        K (1 - pi)), K = 4 (some features are rarely missing, some usually: probe failures,
        low-abundance proteins), B = 1.5, a calibrated on the training set so that the mean
        missing probability over views 2-3 is pi.
  random (rho)             M3. Views 2 and 3 each missing for a sample with probability rho.
  monotone (rho)           M3. View 3 missing for round(rho m) random samples; view 2 also
        missing for a random half of those (platforms added in stages).
  mar_risk (rho)           M3. Views 2 and 3 each missing with P = sigmoid(a + B s_i), s = risk
        score, a calibrated to rate rho (which samples got the extra assays depends on their
        genomics).
  combined (None)          M5. entry_mar (0.1, risk) plus random (0.2): a TCGA-like mix.
  detect (pi, mcar_share)  M6, MNAR sensitivity (outside the MAR guarantee). Proteomics
        (view 3) only: feature j has a detection limit at its training-set quantile
        (1 - mcar_share) q_j, q_j ~ Beta(K pi, K (1 - pi)); entries below it are missing,
        and the remaining entries are missing at random with probability mcar_share * pi
        (detection-limit + random mix, as in the proteomics imputation literature).

Every mechanism draws from a numpy Generator seeded by crc32 of (mechanism, level,
condition, replicate), so masks are reproducible and independent of the fitting.
"""
import zlib

import numpy as np
import torch

B_DRIVER = 1.5
BETA_CONC = 4.0


def _rng(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _calibrate(f, rate):
    """a such that mean(f(a)) = rate, f increasing in a (bisection)."""
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _view1(sim):
    Lam = sim["Lambda_l"][0].double().numpy()
    psi = (sim["psi"][0] if isinstance(sim["psi"], list) else sim["psi"]).double().numpy().reshape(-1)
    beta = sim["beta"].double().numpy().reshape(-1)
    W = Lam / psi[:, None]
    A1 = np.eye(Lam.shape[1]) + Lam.T @ W
    return Lam, W, A1, beta


def driver_weights(sim, driver):
    """Weights w (p_1) of the view-1 score s_i = x_i1^T w; see the module docstring."""
    Lam, W, A1, beta = _view1(sim)
    if driver == "risk":
        return W @ np.linalg.solve(A1, beta)
    if driver == "purity":
        nuis = [k for k in range(Lam.shape[1]) if beta[k] == 0]
        k = max(nuis, key=lambda j: float((Lam[:, j] ** 2).sum()))
        e = np.zeros(Lam.shape[1]); e[k] = 1.0
        return W @ np.linalg.solve(A1, e)          # A1 symmetric
    raise ValueError(f"unknown driver {driver!r}")


def _scores(tr, te, driver):
    w = driver_weights(tr, driver)
    s_tr = tr["X_l"][0].double().numpy() @ w
    s_te = te["X_l"][0].double().numpy() @ w
    mu, sd = s_tr.mean(), s_tr.std(ddof=1)
    return (s_tr - mu) / sd, (s_te - mu) / sd


def _beta_rates(rng, p, pi):
    return rng.beta(BETA_CONC * pi, BETA_CONC * (1 - pi), size=p)


def _with_nan(sim, masks):
    """Copy of sim with X_l entries set to NaN where masks (numpy bool, True = observed) is False."""
    X = []
    for x, m in zip(sim["X_l"], masks):
        x = x.clone()
        x[torch.as_tensor(~m)] = float("nan")
        X.append(x)
    return {**sim, "X_l": X}


def _entry_mar(rng, masks, shapes, s, pi, n_rows):
    """Views 2-3: P(missing) = sigmoid(logit q_j + B s_i + a), a calibrated on training."""
    lq = [_logit(_beta_rates(rng, shapes[0][l][1], pi)) for l in (1, 2)]
    def mean_p(a):
        return np.mean(np.concatenate([_sigmoid(q[None, :] + B_DRIVER * s[0][:, None] + a).ravel() for q in lq]))
    a = _calibrate(mean_p, pi)
    for d in (0, 1):
        for q, l in zip(lq, (1, 2)):
            p = _sigmoid(q[None, :] + B_DRIVER * s[d][:, None] + a)
            masks[d][l] &= rng.random(shapes[d][l]) >= p


def apply_missingness(tr, te, mech, level, cond, rep):
    """Masked copies of the training and test dicts.

    mech / level: see the module docstring.
    Returns (tr_masked, te_masked, info); X_l of the masked dicts hold NaN in the
    missing entries; info has the masks (lists of numpy bool, True = observed) and the
    realised observed fractions."""
    rng = _rng(mech, level, cond, rep)
    shapes = [[tuple(x.shape) for x in d["X_l"]] for d in (tr, te)]
    masks = [[np.ones(s, bool) for s in sh] for sh in shapes]
    n_rows = (shapes[0][0][0], shapes[1][0][0])

    def block_random(rho):
        for d in (0, 1):
            for l in (1, 2):
                masks[d][l][rng.random(n_rows[d]) < rho] = False

    if mech == "entry_mar":
        pi, driver = level
        _entry_mar(rng, masks, shapes, _scores(tr, te, driver), pi, n_rows)
    elif mech == "random":
        block_random(level)
    elif mech == "monotone":
        for d in (0, 1):
            miss3 = rng.choice(n_rows[d], int(round(level * n_rows[d])), replace=False)
            miss2 = rng.choice(miss3, len(miss3) // 2, replace=False)
            masks[d][2][miss3] = False
            masks[d][1][miss2] = False
    elif mech == "mar_risk":
        s = _scores(tr, te, "risk")
        a = _calibrate(lambda a: _sigmoid(a + B_DRIVER * s[0]).mean(), level)
        for d in (0, 1):
            p = _sigmoid(a + B_DRIVER * s[d])
            for l in (1, 2):
                masks[d][l][rng.random(n_rows[d]) < p] = False
    elif mech == "combined":
        _entry_mar(rng, masks, shapes, _scores(tr, te, "risk"), 0.1, n_rows)
        block_random(0.2)
    elif mech == "detect":
        pi, share = level
        X_tr = tr["X_l"][2].double().numpy()
        q = _beta_rates(rng, X_tr.shape[1], pi)
        lim = np.array([np.quantile(X_tr[:, j], (1 - share) * q[j]) for j in range(X_tr.shape[1])])
        for d, sim in ((0, tr), (1, te)):
            X = sim["X_l"][2].double().numpy()
            masks[d][2] &= X >= lim[None, :]
            masks[d][2] &= rng.random(X.shape) >= share * pi
    else:
        raise ValueError(f"unknown mechanism {mech!r}")

    frac = lambda ms: float(sum(m.sum() for m in ms) / sum(m.size for m in ms))
    info = {"train_masks": masks[0], "test_masks": masks[1],
            "obs_frac_train": frac(masks[0]), "obs_frac_test": frac(masks[1]),
            "obs_frac_train_v23": frac(masks[0][1:]), "obs_frac_test_v23": frac(masks[1][1:]),
            "n_complete_train": int(np.all(np.hstack(masks[0]), 1).sum())}
    return _with_nan(tr, masks[0]), _with_nan(te, masks[1]), info
