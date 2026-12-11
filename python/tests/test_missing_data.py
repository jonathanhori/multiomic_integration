"""
Missing-data checks for SupMultiviewShared (docs/viper_shared_extensions_design.md §3).

  1. All-observed masks reproduce the complete-data fit bit for bit (train_model and
     train_model_locally with obs_mask_list of all True vs None).
  2. closed_form_scores with all-True masks equals the unmasked closed form.
  3. risk_metrics.oracle_masked with everything observed equals oracle()'s b*^T x and R*.
  4. process_data with NaN: observed-entry standardisation, masks, 0 in missing entries,
     feature filter on observed count.
  5. A masked fit end to end (30 % MCAR entries + one view missing for 20 % of samples):
     finite losses and parameters, closed-form per-pattern scores close to local
     inference, test MSE well below Var(y).
  6. Masked likelihood: the per-step loss equals the loss of the same data with the
     missing entries changed to other values (they must not enter the ELBO).

usage (from python/):  python tests/test_missing_data.py
"""
import os
import sys

import numpy as np
import torch
import pyro

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import multiview_shared  # noqa: E402,F401
import risk_metrics as rm  # noqa: E402
from constants import Params  # noqa: E402
from run_methods import process_data, train_model, train_model_locally  # noqa: E402
from viper_predict import guide_moments, closed_form_scores  # noqa: E402

FAILS = []


def check(name, ok, msg=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {msg}")
    if not ok:
        FAILS.append(name)


def make_sim(n, n_test=100, p=(40, 40, 40), K=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    Lam = [torch.randn(pl, K, generator=g, dtype=torch.float64) * 0.6 for pl in p]
    psi = [torch.ones(pl, dtype=torch.float64) for pl in p]
    beta = torch.tensor([1.0] + [0.0] * (K - 1), dtype=torch.float64)

    def draw(m):
        Z = torch.randn(m, K, generator=g, dtype=torch.float64)
        X = [Z @ L.T + torch.randn(m, L.shape[0], generator=g, dtype=torch.float64) for L in Lam]
        y = Z @ beta + 0.5 ** 0.5 * torch.randn(m, generator=g, dtype=torch.float64)
        return {"X_l": [x.float() for x in X], "y": y.float().reshape(-1, 1), "K": torch.tensor(K),
                "Z": Z, "Lambda_l": Lam, "psi": psi, "beta": beta, "sigma2_y": torch.tensor([0.5])}
    return draw(n), draw(n_test)


def with_missing(d, frac_entry, frac_block, seed):
    g = torch.Generator().manual_seed(seed)
    X = [x.clone() for x in d["X_l"]]
    for l in (1, 2):
        X[l][torch.rand(X[l].shape, generator=g) < frac_entry] = float("nan")
    rows = torch.rand(X[0].shape[0], generator=g) < frac_block
    X[2][rows] = float("nan")
    return {**d, "X_l": X}


def fit(sub, max_epochs=12, seed=3):
    pyro.clear_param_store(); pyro.set_rng_seed(seed)
    model, h, _ = train_model({"k": 5, "dense_model": False}, {"max_epochs": max_epochs}, sub, None,
                              model_type="shared", write=False)
    return model, h


def part1():
    print("1. all-observed masks == no masks")
    tr, te = make_sim(100)
    sub, tsub, dp = process_data(tr, te, model_type="shared")
    m0, _ = fit(sub)
    s0 = {k: v.detach().clone() for k, v in pyro.get_param_store().items()}
    torch.manual_seed(1)
    m0, _, _ = train_model_locally(m0, {"max_epochs": 10}, tsub, model_type="shared")
    p0 = pyro.get_param_store()[Params.loc_Z_pred].detach().clone()

    sub.obs_mask_list = [torch.ones_like(x, dtype=torch.bool) for x in dp["train_X_l_list_clean"]]
    tsub.obs_mask_list = [torch.ones_like(x, dtype=torch.bool) for x in dp["test_X_l_list_clean"]]
    m1, _ = fit(sub)
    s1 = {k: v.detach().clone() for k, v in pyro.get_param_store().items()}
    torch.manual_seed(1)
    m1, _, _ = train_model_locally(m1, {"max_epochs": 10}, tsub, model_type="shared")
    p1 = pyro.get_param_store()[Params.loc_Z_pred].detach().clone()
    check("train losses", m0.loss_history == m1.loss_history)
    check("train store", s0.keys() == s1.keys() and all(torch.equal(s0[k], s1[k]) for k in s0))
    check("local losses", m0.local_loss_history == m1.local_loss_history)
    check("local scores", torch.equal(p0, p1))
    return tr, te, dp


def part2_3(tr, te, dp):
    print("2. closed form with all-True masks; 3. oracle_masked with everything observed")
    mom = guide_moments(pyro.get_param_store(), dp["L"])
    X = [x.double() for x in dp["test_X_l_list_clean"]]
    a = closed_form_scores(mom, X)
    b = closed_form_scores(mom, X, mask_list=[torch.ones_like(x, dtype=torch.bool) for x in X])
    check("m_z", torch.allclose(a["m_z"], b["m_z"], atol=1e-10))
    check("yhat", torch.allclose(a["yhat"], b["yhat"], atol=1e-10))
    check("pred_var", torch.allclose(a["pred_var"], b["pred_var"], atol=1e-10))

    theta = rm.true_params(tr); orc = rm.oracle(theta)
    Xr = [x.double() for x in te["X_l"]]
    om = rm.oracle_masked(theta, Xr, [torch.ones_like(x, dtype=torch.bool) for x in Xr])
    yb = torch.cat(Xr, 1) @ torch.cat(orc["b_star"])
    check("oracle yhat", torch.allclose(om["yhat"], yb, atol=1e-10))
    check("oracle R*", torch.allclose(om["R_star_O"], torch.full_like(om["R_star_O"], orc["R_star"]), atol=1e-12))
    # dropping view 3 for a sample raises its oracle risk
    O = [torch.ones_like(x, dtype=torch.bool) for x in Xr]; O[2][0] = False
    om2 = rm.oracle_masked(theta, Xr, O)
    check("oracle R*_O rises with a missing view", float(om2["R_star_O"][0]) > orc["R_star"]
          and torch.allclose(om2["R_star_O"][1:], om["R_star_O"][1:]))


def part4():
    print("4. process_data with NaN")
    tr, te = make_sim(100, seed=5)
    trm, tem = with_missing(tr, 0.3, 0.2, 1), with_missing(te, 0.3, 0.2, 2)
    trm["X_l"][1][:, 0] = float("nan"); trm["X_l"][1][:15, 0] = 1.0     # 15 % observed: dropped
    sub, tsub, dp = process_data(trm, tem, model_type="shared")
    f = dp["X_l_list_column_filters"]
    check("feature observed in < 20 % dropped", not bool(f[1][0]) and int(f[1].sum()) == 39)
    for l in range(3):
        X, O = dp["train_X_l_list_clean"][l], dp["train_mask_list"][l]
        mu = (X * O).sum(0) / O.sum(0)
        sd = (((X - mu) ** 2 * O).sum(0) / (O.sum(0) - 1)).sqrt()
        ok = (torch.allclose(mu, torch.zeros_like(mu), atol=1e-5) and torch.allclose(sd, torch.ones_like(sd), atol=1e-4)
              and bool((X[~O] == 0).all()) and not bool(torch.isnan(X).any())
              and torch.equal(O, ~torch.isnan(trm["X_l"][l][:, f[l]])))
        check(f"view {l} observed-entry standardisation and mask", ok)
    check("masks on subsets", sub.obs_mask_list is dp["train_mask_list"] and tsub.obs_mask_list is dp["test_mask_list"])


def part5():
    print("5. masked fit end to end")
    tr, te = make_sim(300, seed=7)
    trm, tem = with_missing(tr, 0.3, 0.2, 3), with_missing(te, 0.3, 0.2, 4)
    sub, tsub, dp = process_data(trm, tem, model_type="shared")
    model, _ = fit(sub, max_epochs=400)
    store = pyro.get_param_store()
    check("finite losses", all(np.isfinite(model.loss_history)))
    check("finite params", all(bool(torch.isfinite(v).all()) for v in store.values()))
    n_obs = dp["train_mask_list"][1].sum(0).float()
    check("q(psi) shape uses observed counts",
          torch.allclose(store[Params.a_psi_l.format(l=1)].detach(), model.a_psi + n_obs / 2))
    mom = guide_moments(store, dp["L"])
    X = [x.double() for x in dp["test_X_l_list_clean"]]
    cf = closed_form_scores(mom, X, mask_list=dp["test_mask_list"])
    torch.manual_seed(0)
    model, _, _ = train_model_locally(model, {}, tsub, model_type="shared")
    m_loc = pyro.get_param_store()[Params.loc_Z_pred].detach().double()
    d = float(torch.linalg.norm(m_loc - cf["m_z"]) / torch.linalg.norm(cf["m_z"]))
    check("local vs closed-form scores", d < 0.15, f"rel. dist {d:.3f}")
    y = dp["test_y_clean"].double().reshape(-1)
    mse_cf = float(((cf["yhat"] - y) ** 2).mean()); mse_loc = float(((m_loc @ mom["m_beta"] - y) ** 2).mean())
    check("test MSE (standardised y) well below 1", mse_cf < 0.6 and mse_loc < 0.6,
          f"closed form {mse_cf:.3f}, local {mse_loc:.3f}")


def part6():
    print("6. missing entries do not enter the ELBO")
    tr, te = make_sim(100, seed=9)
    trm = with_missing(tr, 0.3, 0.2, 5)
    sub, _, dp = process_data(trm, te, model_type="shared")
    m0, _ = fit(sub, max_epochs=5)
    X_alt = [torch.where(O, x, torch.full_like(x, 7.0)) for x, O in zip(dp["train_X_l_list_clean"], dp["train_mask_list"])]
    sub2 = torch.utils.data.TensorDataset(sub.tensors[0], *X_alt, sub.tensors[-1])
    sub2.obs_mask_list = sub.obs_mask_list
    # same SVD start for both (the start uses only observed entries, but fix it anyway)
    m1, _ = fit(sub2, max_epochs=5)
    check("losses identical", np.allclose(m0.loss_history, m1.loss_history, rtol=1e-5),
          f"{m0.loss_history[-1]:.3f} vs {m1.loss_history[-1]:.3f}")


if __name__ == "__main__":
    tr, te, dp = part1()
    part2_3(tr, te, dp)
    part4()
    part5()
    part6()
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
