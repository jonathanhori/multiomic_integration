"""
pytest checks of identification_diagnostics on exact (population) covariances,
p = (30, 40), K = 3 shared factors, K_l = 2 view-specific factors per view, psi = 1.
Theory: docs/viper_shared_theory.pdf §16 (Theorem 16.7, Theorem 16.10, Corollary 16.11).

usage (from python/):  python -m pytest tests/test_identification_diagnostics.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import identification_diagnostics as idd  # noqa: E402

P1, P2, K, KL = 30, 40, 3, 2
TOL = 1e-4


def loadings(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(P1, K)), rng.normal(size=(P2, K)),
            rng.normal(size=(P1, KL)), rng.normal(size=(P2, KL)))


def one_sided(seed=0, a=None):
    """Overlap in view 2 along a: Gamma_2[:, 0] = Lambda_2 a (exact, theta = 0)."""
    L1, L2, G1, G2 = loadings(seed)
    a = np.eye(K)[0] if a is None else a
    G2 = G2.copy()
    G2[:, 0] = L2 @ a
    return L1, L2, G1, G2


def assert_identified(res):
    assert res["status"] == "optimal"
    assert res["max_dev"] < TOL, res


def test_generic_loadings_identified():
    assert_identified(idd.equivalence_set_ranges(*loadings()))


def test_one_sided_overlap_switch():
    """Theorem 16.7(c): E = {I - d e1 e1^T}, d in [0, 1/2] here (u is a column of
    Gamma_2, so u^T (Sigma_sp_2)^+ u = 1), so Pi_11 in [0.5, 1] and tr Pi in [2.5, 3]."""
    res = idd.equivalence_set_ranges(*one_sided())
    assert res["status"] == "optimal"
    np.testing.assert_allclose(res["trace_range"], [2.5, 3.0], atol=1e-3)
    np.testing.assert_allclose(res["diag_ranges"][0], [0.5, 1.0], atol=1e-3)
    np.testing.assert_allclose(res["diag_ranges"][1:], [[1, 1], [1, 1]], atol=1e-3)


def test_two_sided_overlap_switch():
    """Theorem 16.7(d): overlap in both views along a: Pi = I + s a a^T for s on both
    sides of 0, so Pi_11 ranges above and below 1."""
    L1, L2, G1, G2 = one_sided()
    G1 = G1.copy()
    G1[:, 0] = L1 @ np.eye(K)[0]
    res = idd.equivalence_set_ranges(L1, L2, G1, G2)
    lo, hi = res["diag_ranges"][0]
    assert lo < 1 - 0.05 and hi > 1 + 0.05


@pytest.mark.parametrize("beta, identified", [
    (np.array([1.0, 0.0, 0.0]), True),    # beta parallel to a
    (np.array([1.0, 1.0, 0.0]), True),    # oblique: A_2 one-dimensional, not orthogonal to beta
    (np.array([0.0, 1.0, 0.0]), False),   # beta orthogonal to a
])
def test_outcome_O1_pins_along_beta(beta, identified):
    """Theorem 16.10 / Corollary 16.11: Pi beta = beta removes the switch unless
    beta is orthogonal to the overlap direction."""
    res = idd.equivalence_set_ranges(*one_sided(), beta=beta)
    if identified:
        assert_identified(res)
    else:
        np.testing.assert_allclose(res["trace_range"], [2.5, 3.0], atol=1e-3)


def test_reduction_is_exact():
    """The reduced programme (basis of col([L_l, G_l])) gives the full-size answer."""
    args = one_sided()
    for eps in (0.0, 0.05):
        red = idd.equivalence_set_ranges(*args, eps=eps, reduce=True)
        full = idd.equivalence_set_ranges(*args, eps=eps, reduce=False)
        np.testing.assert_allclose(red["trace_range"], full["trace_range"], atol=1e-3)


def test_eps_widens_generic_set():
    """A positive eps gives a nontrivial set even without overlap (weak identification)."""
    res = idd.equivalence_set_ranges(*loadings(), eps=0.5)
    assert res["max_dev"] > TOL


def test_principal_angles():
    L1, L2, G1, G2 = one_sided()
    pa = idd.principal_angles(L2, G2, beta=np.eye(K)[0])
    assert pa["min_angle_deg"] < 1e-3
    assert pa["sin2_beta"] < 1e-10
    gen = idd.principal_angles(*loadings()[1::2])
    assert gen["min_angle_deg"] > 1.0
    assert 0 < idd.principal_angles(L2, G2, beta=np.eye(K)[1])["sin2_beta"] <= 1


def test_whitening_matches_prewhitened():
    rng = np.random.default_rng(3)
    inv_psi = rng.uniform(0.5, 2.0, size=P2)
    L1, L2, G1, G2 = one_sided()
    s = np.sqrt(inv_psi)[:, None]
    a = idd.principal_angles(L2, G2, inv_psi=inv_psi)["angles_deg"]
    b = idd.principal_angles(L2 * s, G2 * s)["angles_deg"]
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_column_activity_flags():
    L1, L2, G1, G2 = loadings()
    L2 = L2.copy()
    L2[:, 2] = 0.0                       # shared column 2 active in view 1 only
    G1 = G1.copy()
    G1[:, 1] = 0.0
    G1[0, 1] = 5.0                       # specific column on a single feature
    rows = idd.column_activity([L1, L2], [G1, G2])
    sh = [r for r in rows if r["block"] == "shared" and r["column"] == 2]
    assert all(r["flag_single_view"] for r in sh)
    sp = [r for r in rows if r["block"] == "specific" and r["view"] == 0 and r["column"] == 1][0]
    assert sp["flag_low_support"] and abs(sp["eff_support"] - 1.0) < 1e-12


def test_shared_block_agreement_rotation_invariant():
    L1, L2, G1, G2 = loadings()
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(K, K)))
    fit_a = {"Lambda": [L1, L2], "Gamma": [G1, G2]}
    fit_b = {"Lambda": [L1 @ Q, L2 @ Q], "Gamma": [G1, G2]}
    fit_c = {"Lambda": [2 * L1, L2], "Gamma": [G1, G2]}
    _, s_ab = idd.shared_block_agreement([fit_a, fit_b])
    assert s_ab["shared_max"] < 1e-6      # subtraction of Gram norms: ~sqrt(machine eps)
    _, s_ac = idd.shared_block_agreement([fit_a, fit_c])
    assert s_ac["shared_max"] > 0.5


def test_fit_loadings_rescales_scores():
    """Scores at sd 0.6 with loadings 1/0.6 larger: the rescaled Gram and cross-covariance
    match the unit-score model."""
    import torch
    from constants import Params
    rng = np.random.default_rng(3)
    n, p, k, kl = 4000, 30, 2, 1
    A = [rng.normal(size=(p, k)) for _ in range(2)]
    B = [rng.normal(size=(p, kl)) for _ in range(2)]
    beta = np.array([1.0, -0.5])
    c = 0.6
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    ps = {Params.loc_beta: t(beta / c), Params.loc_Z: t(c * rng.normal(size=(n, k))),
          Params.scale_Z: t(np.full((n, k), 1e-3))}
    for l in range(2):
        ps[Params.loc_Lambda_l.format(l=l)] = t(A[l] / c)
        ps[Params.loc_Gamma_l.format(l=l)] = t(B[l] / c)
        ps[Params.loc_Phi_l.format(l=l)] = t(c * rng.normal(size=(n, kl)))
        ps[Params.scale_Phi_l.format(l=l)] = t(np.full((n, kl), 1e-3))
        ps[Params.a_psi_l.format(l=l)] = t(np.ones(p)); ps[Params.b_psi_l.format(l=l)] = t(np.ones(p))
    fit = idd.fit_loadings(ps, 2, k)
    for l in range(2):
        assert idd.gram_distance(A[l], fit["Lambda"][l]) < 0.1
        assert idd.gram_distance(B[l], fit["Gamma"][l]) < 0.1
        assert idd.gram_distance(A[l], fit["Lambda_raw"][l]) > 1.0
        np.testing.assert_allclose(fit["Lambda"][l] @ fit["beta"], A[l] @ beta, rtol=0.1, atol=0.1)


def test_effective_split_moves_single_view_columns():
    rng = np.random.default_rng(4)
    p = 40
    L1 = rng.normal(size=(p, 3)); L2 = rng.normal(size=(p, 3))
    L2[:, 2] *= 0.05                       # column 3 essentially view-1 only
    G = [rng.normal(size=(p, 1)) for _ in range(2)]
    Le, Ge, moved = idd.effective_split([L1, L2], G, ratio=0.1)
    assert list(moved) == [2]
    assert Le[0].shape[1] == 2 and Ge[0].shape[1] == 2
    for Lo, Go, Ln, Gn in zip([L1, L2], G, Le, Ge):    # each view's covariance unchanged
        np.testing.assert_allclose(Lo @ Lo.T + Go @ Go.T, Ln @ Ln.T + Gn @ Gn.T, atol=1e-10)
