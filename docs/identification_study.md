# Identification study for the full VIPER model

Started 2026-12-11. Theory: `docs/viper_shared_theory.pdf`, Section 16. Model: `SupMultiviewDecomp` (`python/model.py`), shared factors (Λ_l, Z) and view-specific factors (Γ_l, Φ_l), MGP priors, mean-field SVI. Baseline: JAFAR (`jafar::gibbs_jafar`, D-CUSP prior, Gibbs sampling).

## Purpose

Section 16 shows the following results.
- **Two views:** the shared/view-specific split of each view's covariance is identified unless the shared and specific loadings overlap, i.e. rank[Λ_l, Γ_l] < K + K_l (Theorem 16.7).
- **Overlap in one view:** permits a switch of variance between the shared and specific parts, provided the other view has a spare specific column.
- **Overlap in both views along one direction:** permits a switch with no extra rank.
- **Outcome on shared factors only (O1):** pins the split along β (Theorem 16.10).
- **Outcome on all factors (O2):** gives no such protection (Proposition 16.12).
- **Near-overlap:** weakens identification, with a penalty ∝ sin²θ (Proposition 16.14).
- **Three views:** identify the split whatever the overlap (Proposition 16.9).
- **Predictions:** never affected.

The study checks whether the fitted model behaves as these results predict, and whether the identification diagnostics flag the cells where it does not.

## Data (`R/sim_methods.R: generate_factor_data_overlap`; `R/generate_identification_data.R`)

- **Model:** x_il = Λ_l z_i + Γ_l φ_il + ε_il with ψ = 1 for every feature, so units are whitened.
- **Factors and strengths:** K = 3 shared and K_l = 2 specific factors. Column strengths (squared norms) are drawn from U(20, 50), so detection is not the issue.
- **Outcome and overlap direction:** β = (b1, b2, 0) with b ~ N(0, 1). The overlap direction a is either β/‖β‖ (parallel) or the unit vector in span(e1, e2) orthogonal to β.
- **Overlap construction:** in view 2 (one-sided), or in views 1 and 2 (two-sided), let u = Λ_l a. Set Γ_l[, K_l] = s (cos θ û + sin θ w), with w orthogonal to col(Λ_l) and to the other columns of Γ_l. The realised angle between u and col(Γ_l) is saved.
- **Outcome versions:**
  - O1: y = βᵀz + e.
  - O2: y = βᵀz + β_φᵀφ + e, with β_φ nonzero on the overlapping specific column(s).
  - Outcome SNR 2 in both.
- **Special cells:**
  - *Equivalent pair* (`_eqpair`): the data come from the shifted parameters of Theorem 16.7(c), with Π = (I + t aaᵀ)⁻¹ and half of the overlapping column's variance moved into the shared part. View 1 gains a specific column. Their covariance equals the unshifted one to machine precision. The setting is O1 with a ⟂ β, so β is unchanged. Errors are reported against both truths, which shows which one the fit prefers.
  - *Strong view-1 signal* (`_strongv1`): no overlap, and Γ_1[, 1] has strength 200. It tests whether a strong single-view factor is absorbed into the shared columns. Under O1 with β_k = 0 the two allocations are observationally equivalent (Proposition 16.16), so this cell measures the prior.
- **Seeds:** 1000 × (cell's position in the master list) + replicate.

### Cells

- **Pilot (18 cells × 5 replicates):**
  - two views, n = 500, p = 500 per view;
  - θ ∈ {90, 0} × overlap {one, two} × a {parallel, orthogonal} × outcome {O1, O2};
  - plus the equivalent-pair and strong view-1 cells.
- **Full (106 cells × 20 replicates):**
  - two views: θ ∈ {90, 20, 10, 5, 2, 0} × overlap × a × outcome × n ∈ {500, 200};
  - three views: n = 500, one-sided overlap, θ ∈ {90, 0} × a × outcome;
  - plus the two special cells.
- **Angle grid:** roughly log-spaced in sin²θ. At n = 500 and strength ≈ 35, √n‖u‖²sin²θ is about 23 at 10°, 6 at 5° and 0.9 at 2°, so the weak-identification transition should fall between 5° and 2°.

## Fits (`python/sim_run_identification.py`; `R/identification_jafar.R`)

- **Fitted ranks:** k = K + 10 and k_l = K_l + 10, as in the earlier studies. Spare specific capacity is what makes one-sided switches possible.
- **Optimiser:** StepLR + Adam (lr 0.05, decay 0.9 every 10 epochs), one particle, minibatch 50, 50–400 epochs. Not tuned for the full model.
- **Generating outcome version, 3 starts:**
  - start 0: the stacked-SVD start;
  - starts 1–2: the SVD start moved along a random stretch T of the shared block (Λ_1T, Λ_2T⁻ᵀ, T = exp(S), S symmetric with N(0, 0.3²) entries), plus random specific loadings N(0, 0.3²). Lemma 16.4 says equivalent alternatives have this form.
- **The other outcome version:** start 0 only. This answers the practical question of what fitting O1 (or O2) does to data generated the other way.
- **Coupled shrinkage (addendum):** with `shared_column_shrinkage=True`, generating version, 3 starts. Only in the θ ∈ {90, 0} one-sided cells at n = 500 and the strong view-1 cell. a_s = 10 (TODO).
- **JAFAR:** four chains per dataset with different seeds, each 100,000 iterations with 50,000 burn-in, thinned to 1,000 draws, run in parallel (about 35 minutes per dataset). At the package defaults (20,000 / 15,000 / 10) the bulk ESS of the shared variances was only 80–380. Its outcome uses all factors, like O2, so there is no O1 version.
- **JAFAR convergence:** factors are identified only up to rotation, sign and label, and JAFAR adapts the number of columns, so R-hat on individual loadings is meaningless. The checks use rotation-invariant summaries of each draw: shared variance along û and along each true shared column direction, specific variance along each true specific direction, total shared and specific variance, noise variances, and per-draw test MSE. For each summary: rank-normalised split R-hat and bulk/tail ESS (Vehtari et al. 2021). Rule: R-hat < 1.01 and bulk ESS ≥ 400 on the study quantities (shared variance along û and along the true shared directions, outcome noise, test MSE). In a 100,000-iteration check on a θ = 90 cell these passed, with R-hat ≤ 1.015 and ESS 470–3,800. One thing never mixed: two of four chains held one view-1 specific factor as a shared column that is weak in view 2, and two held it as a specific column, for all 100,000 iterations. That is a discrete allocation mode. The effective split removes it from the shared block (chain spread 0.78 → 0.02). It still moves the totals and the noise slightly, so those are reported but are not part of the rule. Per-draw traces are saved for trace plots. Along a direction the data do not identify, slow mixing is expected rather than a failure; those cells are read against the θ = 90 cells.

## Metrics (one row per fit × view)

**Split recovery** (whitened, rotation-invariant):
- **Scale:** fitted loadings are put on the unit-score scale, Λ_l E_q[zzᵀ]^½ and Γ_l E_q[φ_lφ_lᵀ]^½, with β rescaled to match. The fitted scores are not unit-variance: their second moments are about 0.35–0.5 in the pilot. Without this, every fitted strength is overstated by about 2× (`identification_diagnostics.fit_loadings`).
- **Effective split (`*_eff`):** a shared column that is substantial (≥ 10% of its largest view, TODO) in fewer than two views is counted as view-specific. Each view's covariance is unchanged. Both VIPER and JAFAR often represent a specific factor as a shared column that is near zero in the other view. Theory treats that as an allocation choice (Proposition 16.16), not as a failure of the split, so the `_eff` errors are the primary split errors. The raw errors are kept.
- `shared_err`: ‖Ŝ_sh − S_sh‖_F/‖S_sh‖_F with S_sh = Λ_lΛ_lᵀ.
- `specific_err`: the same for Γ_lΓ_lᵀ.
- `*_alt`: the same against the unshifted truth (equivalent-pair cell).
- `sh_var_u_ratio`: shared variance along the true û = Λ_la/‖Λ_la‖, fitted / true. This is the primary readout: a switch moves variance along û, and the Frobenius error is dominated by estimation noise in the strong directions.
- For JAFAR: posterior mean, 95% interval and coverage of this quantity.

**Spread:**
- `start_spread_shared/specific`: the maximum pairwise relative Gram distance across starts.
- For JAFAR: `post_spread_*`, the posterior mean distance from the posterior mean, and `chain_spread_*`, the largest distance between two chains' posterior means (the analogue of VIPER's start spread).
- Starts agreeing does not prove identification. Along an unidentified direction the likelihood is flat but the prior and the mean-field term are not, so SVI can land on the prior's preferred point every time. Error along û, compared against the θ = 90 cells, is the primary readout.

**Prediction:**
- `test_mse`: posterior-predictive mean against the standardised test y.
- `risk_plugin`: exact risk (raw y) of the plug-in linear predictor b = Σ̂⁻¹ĉ from the fitted means, under the true covariance.
- `rel_excess_risk` = (risk − R*)/Var(y).

**Diagnostics on each fit:**
- smallest principal angle between the active fitted shared and specific columns;
- sin² along the fitted β;
- column activity (active: whitened strength ≥ 1, TODO). Every fitted column's strength is saved in `columns/`, so the threshold can be revised after the run without refitting;
- spare specific columns in use;
- equivalence-set width `eq_maxdev_eps{0, 0.1, 1}` (two-view cells, active columns, Πβ = β under O1).

Fitted loadings are generic, so eps = 0 almost always gives a width of 0. The positive eps levels are the diagnostic, and they are to be calibrated on the θ = 90 cells.

**Ground truth per dataset** (`truth/`): the equivalence set of the true parameters (`identified_truth`, trace range), the realised angles, R* and Var(y). Diagnostics are scored against `identified_truth` (prediction 8).

## Theory predictions to check

1. θ = 90: split recovered and starts agree, for either outcome version.
2. θ = 0, two-sided: split not recovered along a, and starts disagree. The exception is O1 with a ∥ β, where the split along β is pinned.
3. θ = 0, one-sided: a switch needs a spare specific column in the other view. Recovery may still look fine if the MGP shrinks spare columns. The truth sits at the edge of the equivalence set that uses the fewest specific columns; spare-column usage is reported.
4. O1 with a ∥ β is rescued, O1 with a ⟂ β is not, and O2 is not rescued in either case.
5. Error and spread grow smoothly as θ goes from 20 to 0 (weak identification).
6. Three views: recovered even at θ = 0.
7. Predictive risk is roughly flat across cells.
8. The diagnostics (angles, equivalence-set width) flag exactly the cells where recovery fails.

## Running

From the repository root, generate the data once:

```bash
Rscript R/generate_identification_data.R --set pilot
```

Then submit both arrays:

```bash
sbatch cluster/submit_identification.slurm
```

```bash
sbatch cluster/submit_identification_jafar.slurm
```

The report is `sim/identification_study.qmd`, written after the pilot results.

## Open choices (TODO, Jon)

- Strengths U(20, 50); β, β_φ ~ N(0, 1); SNR 2.
- Activity threshold (whitened strength 1). With p = 500, the near-zero loadings of an unconverged column already pass it.
- Size of the random stretch for starts 1–2 (0.3).
- eps levels.
- a_s.
- Optimiser settings for the full model.
- Whitening and spare-column handling in the cross-covariance start (not used by default).
