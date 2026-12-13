"""
Identification diagnostics for the full VIPER model (SupMultiviewDecomp).

Theory: docs/viper_shared_theory.pdf, Section 16. Every function works on loadings in
noise-whitened units, Psi_l^{-1/2} Lambda_l and Psi_l^{-1/2} Gamma_l: pass inv_psi
(E_q[1/psi_l] for a fit, 1/psi_l for the truth) or loadings that are already whitened.

  principal_angles(Lam, Gam)          angles between col(Lambda_l) and col(Gamma_l), and the
                                      overlap sin^2 theta_l(a) along a direction a (e.g. beta)
  equivalence_set_ranges(L1, L2, G1, G2, beta, eps)
                                      range of Pi over the (eps-)equivalence set of
                                      Proposition 16.5 for two views (cvxpy + CLARABEL)
  column_activity(Lam_list, Gam_list) per-column strength per view, effective support, flags
  shared_block_agreement(fits)        rotation-invariant start-to-start distances of the
                                      whitened Lambda_l Lambda_l^T and Gamma_l Gamma_l^T
  active_columns(...)                 prune columns the MGP has switched off (needed before
                                      the equivalence set: Theorem 16.7 assumes full rank)
  effective_split(Lam, Gam, ratio)    move shared columns substantial in < 2 views to the specific block
  fit_loadings(param_store, L, k)     posterior means from a fitted handler's param store,
                                      loadings on the unit-score scale (Lambda E[zz^T]^(1/2))

Reduction used by equivalence_set_ranges: both PSD constraints live in col([Lambda_l, Gamma_l])
(dimension <= K + K_l); outside it the matrices are 0, which satisfies >= -eps I for eps >= 0.
So the p_l x p_l constraints are replaced, exactly, by r_l x r_l ones in an orthonormal
basis of that span (reduce=False keeps the full-size programme, for checking).
"""
import itertools

import numpy as np

try:
    import cvxpy as cp
except ImportError:  # only equivalence_set_ranges needs it
    cp = None


def _np(M):
    """torch tensor or array -> float64 numpy array."""
    if hasattr(M, "detach"):
        M = M.detach().cpu().numpy()
    return np.asarray(M, dtype=float)


def whiten(M, inv_psi=None):
    """Psi^{-1/2} M for a (p, k) loading matrix; inv_psi is (p,) E[1/psi] (None: as is)."""
    M = _np(M)
    if inv_psi is None:
        return M
    return M * np.sqrt(_np(inv_psi))[:, None]


def active_columns(M, min_strength=1.0):
    """Boolean mask of columns with whitened squared norm >= min_strength.

    TODO(Jon): the threshold. 1.0 means the column explains at least one feature's
    worth of noise variance in total; the MGP leaves switched-off columns many orders
    of magnitude below this, so the result is not sensitive to the exact value."""
    return (_np(M) ** 2).sum(0) >= min_strength


def _orth(M, rtol=1e-10):
    """Orthonormal basis of col(M) (SVD, numerical rank with relative tolerance)."""
    if M.shape[1] == 0:
        return np.zeros((M.shape[0], 0))
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    r = int((s > rtol * max(s[0], 1e-300)).sum())
    return U[:, :r]


# ---------------------------------------------------------------------------------------
# Principal angles and overlap
# ---------------------------------------------------------------------------------------
def sin2_along(Lam, Gam, a, inv_psi=None):
    """sin^2 of the whitened angle between Lambda a and col(Gamma):
    ||(I - P_Gamma) Lambda a||^2 / ||Lambda a||^2 (Proposition 16.14). 1 = no overlap
    along a, 0 = Lambda a lies in col(Gamma)."""
    L, G = whiten(Lam, inv_psi), whiten(Gam, inv_psi)
    u = L @ _np(a).reshape(-1)
    nu = float(u @ u)
    if nu == 0:
        return np.nan
    Q = _orth(G)
    r = u - Q @ (Q.T @ u)
    return float(r @ r) / nu


def principal_angles(Lam, Gam, inv_psi=None, beta=None):
    """Principal angles (degrees, ascending) between col(Lambda_l) and col(Gamma_l) in
    whitened units, and the overlap along beta.

    Returns {"angles_deg": array of min(rank Lambda, rank Gamma) angles,
             "min_angle_deg": smallest angle (nan if either block is empty),
             "sin2_beta": ||(I - P_Gamma) Lambda beta||^2 / ||Lambda beta||^2 (nan if beta None)}
    """
    L, G = whiten(Lam, inv_psi), whiten(Gam, inv_psi)
    QL, QG = _orth(L), _orth(G)
    if QL.shape[1] == 0 or QG.shape[1] == 0:
        ang = np.array([])
    else:
        cos = np.clip(np.linalg.svd(QL.T @ QG, compute_uv=False), -1.0, 1.0)
        ang = np.sort(np.degrees(np.arccos(cos)))
    return {"angles_deg": ang,
            "min_angle_deg": float(ang[0]) if ang.size else np.nan,
            "sin2_beta": np.nan if beta is None else sin2_along(L, G, beta)}


# ---------------------------------------------------------------------------------------
# Equivalence set (two views)
# ---------------------------------------------------------------------------------------
def _reduce(L, G):
    """Coordinates of L and S = L L^T + G G^T in an orthonormal basis of col([L, G])."""
    LG = np.hstack([L, G])
    Q = _orth(LG)
    C = Q.T @ LG                     # coordinates of [L, G]; S = Q (C C^T) Q^T
    B = C @ C.T
    return Q.T @ L, (B + B.T) / 2


def equivalence_set_ranges(L1, L2, G1, G2, beta=None, eps=0.0, inv_psi=None,
                           reduce=True, solver="CLARABEL", pi_floor=1e-8):
    """Range of Pi over the (eps-)equivalence set of a two-view fit (Proposition 16.5(b)):

        E_eps = {Pi = Pi^T >= pi_floor I :  S1 - L1 Pi L1^T >= -eps I,
                                          [[S2, L2], [L2^T, Pi]] >= -eps I},
        S_l = L_l L_l^T + G_l G_l^T (whitened low-rank part of view l),

    plus Pi beta = beta when beta is given (outcome version O1, Theorem 16.10). Pi = I is
    always in E_eps; the split is identified iff E_0 = {I} (Theorem 16.7).

    Pass only active columns (active_columns): a shared column that is ~0 in a view breaks
    the full-rank assumption (I3) and makes the range unbounded in its direction.

    inv_psi : None, or (inv_psi_1, inv_psi_2) to whiten the loadings first.

    Returns dict:
      diag_ranges  (K, 2) array of [min, max] of Pi[k, k]
      trace_range  [min, max] of tr(Pi)  (rotation-invariant)
      max_dev      max |range - 1| over the diagonal ranges and trace_range / K
      status       "optimal" if every programme solved, else the first other status
    """
    if cp is None:
        raise ImportError("equivalence_set_ranges needs cvxpy (pip install cvxpy)")
    ip = (None, None) if inv_psi is None else inv_psi
    L1, G1 = whiten(L1, ip[0]), whiten(G1, ip[0])
    L2, G2 = whiten(L2, ip[1]), whiten(G2, ip[1])
    K = L1.shape[1]
    if L2.shape[1] != K:
        raise ValueError("L1 and L2 must have the same number of shared columns")
    if reduce:
        A1, B1 = _reduce(L1, G1)
        A2, B2 = _reduce(L2, G2)
    else:
        A1, B1 = L1, L1 @ L1.T + G1 @ G1.T
        A2, B2 = L2, L2 @ L2.T + G2 @ G2.T
    r1, r2 = B1.shape[0], B2.shape[0]

    Pi = cp.Variable((K, K), symmetric=True)
    cons = [Pi >> pi_floor * np.eye(K),
            B1 - A1 @ Pi @ A1.T >> -eps * np.eye(r1),
            cp.bmat([[B2, A2], [A2.T, Pi]]) >> -eps * np.eye(r2 + K)]
    if beta is not None:
        b = _np(beta).reshape(-1)
        cons.append(Pi @ b == b)

    status = "optimal"

    def solve(obj):
        nonlocal status
        prob = cp.Problem(obj, cons)
        try:
            prob.solve(solver=solver)
        except cp.error.SolverError:
            prob.solve(solver="SCS")
        if prob.status not in ("optimal", "optimal_inaccurate") and status == "optimal":
            status = prob.status
        return float(prob.value) if prob.value is not None else np.nan

    diag = np.array([[solve(cp.Minimize(Pi[k, k])), solve(cp.Maximize(Pi[k, k]))]
                     for k in range(K)])
    tr = np.array([solve(cp.Minimize(cp.trace(Pi))), solve(cp.Maximize(cp.trace(Pi)))])
    max_dev = float(np.nanmax(np.abs(np.concatenate([diag.ravel(), tr / K]) - 1.0)))
    return {"diag_ranges": diag, "trace_range": tr, "max_dev": max_dev, "status": status}


# ---------------------------------------------------------------------------------------
# Column activity
# ---------------------------------------------------------------------------------------
def effective_split(Lam_list, Gam_list, ratio=0.1):
    """Reassign shared columns that are substantial in fewer than two views.

    Shared column j has strength s_lj = ||Lambda_l[:, j]||^2 in view l (whitened). It counts
    as shared if at least two views have s_lj >= ratio * max_l s_lj; otherwise it is moved,
    in every view, from Lambda_l to Gamma_l. Each view's covariance Lambda_l Lambda_l^T +
    Gamma_l Gamma_l^T is unchanged; only the (negligible) cross-view term of that column is
    dropped. Theory (Prop. 16.16): a shared column that is zero in all but one view is
    observationally a view-specific factor, so the split is compared after this step.
    TODO(Jon): ratio (default 0.1, i.e. the weaker view carries < 10 % of the stronger's
    variance in that column).
    Returns (Lam_eff, Gam_eff, moved) with moved the indices of the reassigned columns."""
    S = np.stack([(_np(M) ** 2).sum(0) for M in Lam_list])          # views x k
    mx = S.max(0)
    keep = ((S >= ratio * np.maximum(mx, 1e-300)) & (mx > 0)).sum(0) >= 2
    moved = np.flatnonzero(~keep)
    Lam_eff = [_np(M)[:, keep] for M in Lam_list]
    Gam_eff = [np.hstack([_np(G), _np(M)[:, ~keep]]) for M, G in zip(Lam_list, Gam_list)]
    return Lam_eff, Gam_eff, moved


def column_activity(Lam_list, Gam_list, inv_psi_list=None, min_strength=1.0, min_support=3.0):
    """Per-column activity in whitened units.

    For each shared column k and view l: strength ||lambda_lk||^2 and effective support
    (sum_j l_j^2)^2 / sum_j l_j^4 (number of features it effectively loads on); the same
    for each view-specific column. Flags (Propositions 16.16, 16.17):
      shared_views_active   number of views where the shared column is active
      flag_single_view      shared column active in exactly one view (allocation: really
                            view-specific, unless it is predictive under O1)
      flag_low_support      active column with effective support < min_support (not
                            separable from noise)

    Returns a list of dicts (one per column x view), ready for pandas.DataFrame.
    """
    L = len(Lam_list)
    ip = [None] * L if inv_psi_list is None else inv_psi_list
    rows = []

    def stats(c):
        s2 = float((c ** 2).sum())
        s4 = float((c ** 4).sum())
        return s2, (s2 ** 2 / s4) if s4 > 0 else 0.0

    Lw = [whiten(M, w) for M, w in zip(Lam_list, ip)]
    K = Lw[0].shape[1]
    for k in range(K):
        st = [stats(Lw[l][:, k]) for l in range(L)]
        n_act = sum(s[0] >= min_strength for s in st)
        for l in range(L):
            act = st[l][0] >= min_strength
            rows.append({"block": "shared", "view": l, "column": k,
                         "strength": st[l][0], "eff_support": st[l][1], "active": act,
                         "shared_views_active": n_act,
                         "flag_single_view": n_act == 1,
                         "flag_low_support": act and st[l][1] < min_support})
    for l, (G, w) in enumerate(zip(Gam_list, ip)):
        Gw = whiten(G, w)
        for k in range(Gw.shape[1]):
            s2, sup = stats(Gw[:, k])
            act = s2 >= min_strength
            rows.append({"block": "specific", "view": l, "column": k, "strength": s2,
                         "eff_support": sup, "active": act, "shared_views_active": np.nan,
                         "flag_single_view": False,
                         "flag_low_support": act and sup < min_support})
    return rows


# ---------------------------------------------------------------------------------------
# Multi-start agreement
# ---------------------------------------------------------------------------------------
def gram_distance(A, B):
    """||A A^T - B B^T||_F / ||A A^T||_F without forming p x p matrices."""
    A, B = _np(A), _np(B)
    aa, bb, ab = A.T @ A, B.T @ B, A.T @ B
    num = (aa ** 2).sum() + (bb ** 2).sum() - 2 * (ab ** 2).sum()
    den = (aa ** 2).sum()
    return float(np.sqrt(max(num, 0.0) / den)) if den > 0 else np.nan


def shared_block_agreement(fits):
    """Rotation-invariant agreement of fits from different starts.

    fits : list of dicts with "Lambda" (list over views of (p_l, K)), "Gamma" (list of
        (p_l, K_l)) and optionally "inv_psi" (list of (p_l,)).
    For every pair of fits and every view: the relative Frobenius distance of the
    whitened Lambda_l Lambda_l^T and of Gamma_l Gamma_l^T (relative to the first of the
    pair; whitened with each fit's own inv_psi).

    Returns list of dicts {"view", "pair", "shared_dist", "specific_dist"} and the
    summary {"shared_max": ..., "specific_max": ...} as the second value.
    """
    rows = []
    for (i, a), (j, b) in itertools.combinations(enumerate(fits), 2):
        for l in range(len(a["Lambda"])):
            wa = a.get("inv_psi", [None] * len(a["Lambda"]))[l]
            wb = b.get("inv_psi", [None] * len(b["Lambda"]))[l]
            rows.append({"view": l, "pair": (i, j),
                         "shared_dist": gram_distance(whiten(a["Lambda"][l], wa),
                                                      whiten(b["Lambda"][l], wb)),
                         "specific_dist": gram_distance(whiten(a["Gamma"][l], wa),
                                                        whiten(b["Gamma"][l], wb))})
    summ = {"shared_max": max((r["shared_dist"] for r in rows), default=np.nan),
            "specific_max": max((r["specific_dist"] for r in rows), default=np.nan)}
    return rows, summ


# ---------------------------------------------------------------------------------------
# Extract posterior means from a fitted full model
# ---------------------------------------------------------------------------------------
def _second_moment(param_store, loc, scale):
    """E_q[s s^T] / n of a score block from its mean-field posterior (loc n x k, scale n x k)."""
    m, sd = _np(param_store[loc]), _np(param_store[scale])
    return (m.T @ m + np.diag((sd ** 2).sum(0))) / m.shape[0]


def _sym_sqrt(M):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def _mgp_column_scales(param_store, L):
    """MGP column scales per view: E_q[tau_h] = prod_{m<=h} a_m/b_m and the typical prior
    loading variance mean_j E_q[1/rho_jh] * exp(-E_q[log tau_h]) (NaN where q(rho) has
    shape <= 1), for the shared ("tau_shared", "prior_var_shared") and view-specific
    ("tau_specific", "prior_var_specific") columns. With shared_column_shrinkage the shared
    tau is the common one times E_q[s_l]. Empty dict for a dense-prior fit."""
    from constants import Params
    from scipy.special import digamma
    keys = list(param_store.keys())
    if Params.a_rho_lambda_l.format(l=0) not in keys:
        return {}
    g = lambda nm: _np(param_store[nm]).astype(float)

    def scales(a, b, ar, br, extra_mean=1.0, extra_log=0.0):
        Etau = np.cumprod(a / b) * extra_mean
        Elog = np.cumsum(digamma(a) - np.log(b)) + extra_log
        inv_rho = np.where(ar > 1, br / np.maximum(ar - 1, 1e-12), np.nan).mean(0)
        return Etau, inv_rho * np.exp(-Elog)

    out = {"tau_shared": [], "prior_var_shared": [], "tau_specific": [], "prior_var_specific": []}
    coupled = Params.a_delta_lambda_shared in keys
    for l in range(L):
        ar, br = g(Params.a_rho_lambda_l.format(l=l)), g(Params.b_rho_lambda_l.format(l=l))
        if coupled:
            a, b = g(Params.a_delta_lambda_shared), g(Params.b_delta_lambda_shared)
            sa, sb = (1.0, 1.0) if l == 0 else (g(Params.a_s_lambda_l.format(l=l)), g(Params.b_s_lambda_l.format(l=l)))
            em = 1.0 if l == 0 else float(sa / sb)
            el = 0.0 if l == 0 else float(digamma(sa) - np.log(sb))
            t, v = scales(a, b, ar, br, em, el)
        else:
            t, v = scales(g(Params.a_delta_lambda_l.format(l=l)), g(Params.b_delta_lambda_l.format(l=l)), ar, br)
        out["tau_shared"].append(t); out["prior_var_shared"].append(v)
        t, v = scales(g(Params.a_delta_gamma_l.format(l=l)), g(Params.b_delta_gamma_l.format(l=l)),
                      g(Params.a_rho_gamma_l.format(l=l)), g(Params.b_rho_gamma_l.format(l=l)))
        out["tau_specific"].append(t); out["prior_var_specific"].append(v)
    return out


def fit_loadings(param_store, L, k, rescale_scores=True):
    """Posterior means of a fitted SupMultiviewDecomp from its param store:
    {"Lambda": [Lambda_l], "Gamma": [Gamma_l], "inv_psi": [E_q 1/psi_l = a/b],
     "beta": shared outcome coefficients, "beta_view": view-specific ones (O2, view order),
     "Ezz", "Epp": second moments of the training scores}.

    The likelihood sees scores and loadings only through their product, and the fitted
    scores are not unit-variance (in the identification pilot E_q[z z^T] has diagonal
    about 0.35-0.5, with the loadings correspondingly larger). With rescale_scores=True
    (default) the loadings are put on the unit-score scale, Lambda_l R with
    R = E_q[z z^T]^(1/2) (and Gamma_l E_q[phi_l phi_l^T]^(1/2)), and the outcome
    coefficients become R beta, so that Lambda_l Lambda_l^T is the fitted shared
    covariance and Lambda beta the fitted cross-covariance, comparable with the truth
    (z ~ N(0, I)). The raw locations are kept as "Lambda_raw" / "Gamma_raw"."""
    from constants import Params
    g = lambda nm: _np(param_store[nm])
    beta = g(Params.loc_beta).reshape(-1)
    Lam = [g(Params.loc_Lambda_l.format(l=l)) for l in range(L)]
    Gam = [g(Params.loc_Gamma_l.format(l=l)) for l in range(L)]
    out = {"Lambda_raw": Lam, "Gamma_raw": Gam,
           "inv_psi": [g(Params.a_psi_l.format(l=l)) / g(Params.b_psi_l.format(l=l)) for l in range(L)]}
    b_sh = beta[:k]
    b_vw = [beta[k + sum(G.shape[1] for G in Gam[:l]): k + sum(G.shape[1] for G in Gam[:l + 1])]
            for l in range(L)] if beta.size > k else None
    if rescale_scores:
        Ezz = _second_moment(param_store, Params.loc_Z, Params.scale_Z)
        Epp = [_second_moment(param_store, Params.loc_Phi_l.format(l=l), Params.scale_Phi_l.format(l=l))
               for l in range(L)]
        R, Rl = _sym_sqrt(Ezz), [_sym_sqrt(E) for E in Epp]
        Lam = [M @ R for M in Lam]
        Gam = [G @ r for G, r in zip(Gam, Rl)]
        b_sh = R @ b_sh
        if b_vw is not None:
            b_vw = [r @ b for r, b in zip(Rl, b_vw)]
        out.update(Ezz=Ezz, Epp=Epp)
    out.update(_mgp_column_scales(param_store, L))
    out.update(Lambda=Lam, Gamma=Gam, beta=b_sh,
               beta_view=np.concatenate(b_vw) if b_vw is not None else beta[k:])
    return out
