# VIPER-Shared: four extensions — design

Status: design only, nothing implemented. Written 2026-11-12.
Covers (1) several outcome-relevant factors in the controlled-strength study,
(2) covariates (fixed effects), (3) entry-wise and blockwise missing data under MAR,
(4) right-censored outcomes. Each section gives the model change, what changes in
the code, the data-generating process, the scenario grid, the comparators and the
metrics.

Notation follows `docs/controlled_strength_data.md`: $L$ views, $P=\sum_l p_l$,
$\gamma = P/n$, unit noise $\psi_j = 1$, strength of factor $k$
$g_k = \sum_j \Lambda_{jk}^2/\psi_j$, $G = \sum_l \Lambda_l^\top\Psi_l^{-1}\Lambda_l$,
$A = I + G$.

---

## 0. Shared groundwork (do first)

**Ground rules (2026-11-17).**

- *Structure-only refactor, done.* `SupMultiviewShared` now builds its eight
  methods from shared helpers. The `forward_*`, `guide_*` and `predict_*` names are
  unchanged, and the model math is copied verbatim.
  `python/tests/test_shared_refactor_equivalence.py` checks bit-identical results
  against the frozen pre-refactor copy `python/tests/legacy_multiview_shared.py`:
  every prior / outcome / `conjugate_shapes` combination, training, local prediction,
  `Predictive` draws, and the `run_methods` pipeline. Every extension below must keep
  this test passing with the extension switched off.
- *Current defaults.* All new simulation runners take the training and model
  settings from `run_methods.with_defaults("shared", ...)` (`_TRAIN_DEFAULTS`,
  `_MODEL_CONFIG_DEFAULTS`: eta 0.3, t 0.005, minibatch fraction 0.1,
  `avg_param_change` stopping, SVD init, init scales 0.01 / 0.1, conjugate shapes).
  No hard-coded copies in runners.
- *Exact strengths.* Every extension study generates data with
  `rescale_to_target = TRUE`, so each relevant factor's realised strength equals its
  target (see Decisions, item 6).
- *No regression.* Each study's baseline cells (extension off) are checked cell by
  cell (n, P, c) against the current-defaults controlled results before any
  extension result is reported. Judged on CV MSE and the usual baselines.

1. **Batch layout as a dict.** `handler.do_inference` reads the batch by position
   (`[idx, X_1..X_L, (cens), y]`). Covariates, masks and event indicators would add
   three more optional positions. Replace with a `Dataset` that yields a dict
   `{idx, X: [..], M: [..] | None, W: [..] | None, y, event | None}` and pass it as
   keyword arguments to `model(...)` / `guide(...)`. Old call sites keep working
   through a small adapter in `run_methods.process_data`.
2. **One generator with switches.** Generalise
   `generate_factor_data_shared_controlled` rather than writing four new ones:
   vector `g_target`, covariates, missingness and survival outcome are post-steps on
   the same $(\Lambda, \Psi, z)$, so every extension's scenario has a "no extension"
   cell that equals an existing controlled cell. Missingness and censoring are
   applied *after* the complete data are drawn and the complete data are saved too,
   so the complete-data fit is always available as a reference.
3. **Oracles in `risk_metrics.py`** for each extension (below). Exact risk stays a
   diagnostic; tuning, if any, stays on CV outcome MSE.
4. **A "VIPER scores + OLS" comparator.** Phase 2 found VIPER loses to PCA5 even at
   $c = 10$ where its $\hat\kappa^2$ matches PCA's, so the loss is in the
   scores-to-prediction step. Refitting OLS of $y$ on VIPER's closed-form training
   scores separates direction recovery from the $\hat\beta$ step. Add it to every
   study below; otherwise each extension inherits that unexplained gap.

---

## 1. Several outcome-relevant factors (controlled strength)

No model change. VIPER-Shared already has $\beta \in \mathbb{R}^K$.

### Data-generating process

$m$ relevant factors $k^*_1..k^*_m$, each on its **own disjoint support**
$S_r$ with $s_r = \mathrm{round}(g_{target,r}/a^2)$ features, plus $K_{nuis}=4$ strong
nuisance factors on the remaining features (as now). With disjoint supports $G$ is
block diagonal on the relevant columns, so each $g_r$ is an eigenvalue of $G$ and
the single-factor theory applies factor by factor.

$$
y_i = \sum_{r=1}^m \beta_r z_{ik^*_r} + \theta^\top\varepsilon_i + e_i ,\qquad
\beta_r = \pm\sqrt{\omega_r\,V_s},\ \ \sum_r\omega_r = 1,\ \ \sigma_y^2 = V_s/\mathrm{SNR}_y .
$$

$\omega_r$ is factor $r$'s share of the signal variance $V_s$ (fixed, not random,
so a cell's design is what it says; signs random). New generator arguments:
`g_target` (vector), `omega` (vector), `support_views` (optional list: which views
factor $r$ loads on), `overlap` (fraction of $S_r$ shared with nuisance support,
default 0).

**Oracle.** $R^* = \sigma_y^2 + \beta^\top A^{-1}\beta$ (unchanged formula, $\beta$
now has $m$ non-zeros). **Theory curve** (disjoint supports, distinct strengths,
independent recovery):
$R(\kappa^2_1..\kappa^2_m) \approx \sigma_y^2 + \sum_r \beta_r^2/(1+g_r\kappa_r^2)$,
with $\kappa^2_{PCA}(g_r)$ and $\kappa^2_{OL}(g_r)$ as now. Equal strengths make the
eigenvalues degenerate: individual directions are not identified but the subspace
is, so for scenario A measure subspace recovery
$\bar\kappa^2 = \tfrac1m\lVert \hat U^\top U\rVert_F^2$ instead of per-factor $\kappa^2$.

### Scenarios

| | Question | Design |
|---|---|---|
| **A. Equal weak** | Do two weak factors add up (more headroom than one)? | $m=2$, $g_1=g_2=c\sqrt\gamma$, $\omega=(.5,.5)$ |
| **B. Strong + weak** (main) | Does supervision recover the weak factor when a strong relevant factor already explains part of $y$? This is where unsupervised methods should miss signal: PCA picks the strong one, drops the weak one | $m=2$, $g_1=10\sqrt\gamma$, $g_2 = c\sqrt\gamma$; $\omega_2 \in \{0.25, 0.5, 0.75\}$ |
| **C. View-restricted** | Factor 1 loads on all views, factor 2 on one view only | B with `support_views = [all, {3}]` |
| **D. Overlap** | Relevant and nuisance supports overlap, $G$ not block diagonal | B with `overlap` $\in \{0, 0.5\}$ |
| **E. Dilution** | Fixed total signal spread over more factors | $m \in \{1,2,4\}$, equal $\omega$, equal $g = c\sqrt\gamma$ |
| **F. High-PVE + weak** (added 2026-11-24) | When one predictive factor is as large as the nuisance factors (PVE ~15 %) and another is weak, are both found, and does a factor-selection rule keep both (high PVE with $\beta \ne 0$, and low PVE with $\beta \ne 0$)? | $\beta$ on nuisance column 1 (`omega_nuis`), $m = 1$ weak factor $g = c\sqrt\gamma$; $\omega_2 \in \{0.25, 0.5, 0.75\}$ (weak share) |

Grid (per design, matched to the single-factor grid on 2026-11-19): $n \in \{100, 200,
500\}$; $P \in \{600, 3000\}$ with $c \in \{0.3, 0.6, 1, 1.5, 2, 3, 10\}$, and
$P = 10000$ with $c \in \{0.3, 1, 3, 10\}$ ($c = 10$ is the tie check); 10 replicates.
Strong + weak is $54 \times 3\ (\omega_2) = 162$ cells; run it first, equal weak and
dilution second, view-restricted and overlap only if strong + weak shows a VIPER
advantage anywhere. $K_{fit} = 15$, MGP, $w = 1$ (settled rule).

**Methods.** As Phase 2 (`viper_k15`, `pca5_ols`, `pca15_ols`, `mofa`, `ridge`,
`elastic_net`, `oracle`, `oracle_known_z`) plus `viper_scores_ols` (§0.4) and
`pca_k_ols` with $K$ chosen by parallel analysis (fair PCA when $m$ varies).

**Metrics.** Exact relative excess risk; per-factor $\hat\kappa^2_r$ (best-matching
column after alignment) and subspace $\bar\kappa^2$; number of active VIPER columns
($E_q[\tau_k]$ below threshold) vs $4+m$; $\hat\beta_r$ coverage after alignment.

**Code.** `sim_methods.R` (vector `g_target`, `omega`, `support_views`, `overlap`),
`check_controlled_generator.R` (per-factor $g$, block-diagonal $G$, $\mathrm{Var}(y)$),
`risk_metrics.py` (multi-factor theory curve, subspace $\kappa^2$),
`controlled_scoring.py` (per-factor alignment), a new runner
`sim_run_shared_multifactor.py` reusing `sim_run_shared_parallel._run_rep`.

---

## 2. Covariates (fixed effects)

### Model

$w_i \in \mathbb{R}^{q_x}$ enter the views, $v_i \in \mathbb{R}^{q_y}$ the outcome
(usually $v_i = w_i$; both include an intercept column only where the data are not
already centred):

$$
x_{il} = \Lambda_l z_i + B_l w_i + \varepsilon_{il},\qquad
y_i = \beta^\top z_i + \alpha^\top v_i + e_i,\qquad z_i \sim N(0, I_K).
$$

- Priors: $B_l \sim N(0, \sigma_B^2)$ elementwise, $\alpha \sim N(0, \sigma_\alpha^2)$,
  weakly informative ($\sigma = 10$ on standardised covariates). No shrinkage: $q$ is
  small and these are effects the user chose to adjust for.
- Guide: mean-field Normal for $B_l$ and $\alpha$, initialised by OLS of $X_l$ and
  $y$ on $W$ (cheap and removes the warm-up where $Z$ absorbs covariate effects).
- Identifiability: with $z \perp w$ a priori, $\Lambda_l z$ captures only variation
  orthogonal to $W$ in expectation. Factors that are *caused* by covariates (e.g. a
  batch that shifts a biological factor) would need $z_i \sim N(\Gamma w_i, I)$; keep
  that as an optional switch (`covariates_in_factor_mean`), off by default, because
  it makes $B_l$ and $\Lambda_l\Gamma$ non-identified.
- **Closed-form prediction** (extends `viper_predict.closed_form_scores`):
  $E[z\mid x, w] = A^{-1}\sum_l\Lambda_l^\top\Psi_l^{-1}(x_l - B_l w)$,
  $\hat y = \beta^\top E[z\mid x,w] + \alpha^\top v$. Covariates are observed at
  test time, so local inference changes only by subtracting $B_l w$.
- Standardisation: centre/scale continuous covariates with training statistics;
  one-hot categorical ones with a reference level.

### Data-generating process

Controlled DGP (one relevant factor, strength $c\sqrt\gamma$) plus
$w_i = (\text{batch} \sim \mathrm{Bern}(0.5),\ \text{age-like} \sim N(0,1))$.

- View effects: $B_l$ has $\mathrm{Bern}(d_B)$-sparse $N(0, b_x^2)$ rows; strength of
  the covariate signal in the views set like $g$: $g_B = \sum_j B_{j\cdot}^2$ as a
  multiple of the nuisance strength.
- Outcome effects: $\alpha$ scaled so $\alpha^\top v$ explains a share $r_\alpha$ of
  $\mathrm{Var}(y)$.
- Confounding: $z_{ik^*} = \rho_{wz}\,\tilde w_i + \sqrt{1-\rho_{wz}^2}\,u_i$
  ($\tilde w$ = standardised age-like covariate), so the relevant factor correlates
  with a covariate.

**Oracle.** Best linear predictor of $y$ from $(x, w)$: $(x,w)$ jointly Gaussian
given batch, so $R^*$ is computed from $\mathrm{Cov}$ blocks as now with $w$
appended (exact; add to `risk_metrics.oracle`).

### Scenarios

| | Truth | What it tests |
|---|---|---|
| **C1. View-only (batch effect)** | $B \ne 0$, $\alpha=0$, $\rho_{wz}=0$; $g_B/g_{nuis} \in \{0.5, 2\}$ | Without adjustment a batch column eats a factor; does adjusting improve relevant-factor recovery? |
| **C2. Outcome-only** | $B=0$, $r_\alpha \in \{0.2, 0.5\}$ | Adjusting removes outcome noise, i.e. raises effective $\mathrm{SNR}_y$; theory: detection of a weak factor improves |
| **C3. Both + confounding** (main) | $B\ne0$, $r_\alpha=0.3$, $\rho_{wz} \in \{0, 0.3, 0.6\}$ | Bias in $\hat\beta$ and $\hat\alpha$; whether residualising first is equivalent |
| **C4. Misspecified** | Covariate effect nonlinear in views (age²) | Robustness; adjust for linear age only |

Grid: $n \in \{200, 500\}$, $P = 600$ (plus $3000$ for C3), $c \in \{1, 3, 10\}$,
10 replicates.

**Methods.** VIPER without covariates; **VIPER with covariates**; two-step
(residualise each $X_l$ and $y$ on $W$, then VIPER); PCA on residualised $X$ + OLS
on (scores, $W$); ridge on $(X, W)$ with $W$ unpenalised; MOFA2 on residualised
views + OLS with $W$; oracle.

**Metrics.** Exact excess risk; $\hat\kappa^2$ of the relevant factor; bias,
RMSE and 95% coverage of $\hat\alpha$ and $\hat\beta$ (after sign alignment);
$\lVert\hat B_l - B_l\rVert_F/\lVert B_l\rVert_F$.

**Code.** `multiview_shared.py` (sites `B_l`, `alpha`; constants in `constants.py`),
`viper_predict.py`, `run_methods.process_data` (accept `W`, `V`), `sim_methods.R`
(`covariates = list(...)` argument), `risk_metrics.py`.

---

## 3. Missing data: entry-wise and blockwise (MAR)

### Model

Observation mask $M_{il} \in \{0,1\}^{p_l}$ (1 = observed). Under MAR the missing
mechanism is ignorable for likelihood-based inference, so the likelihood is the
product over observed entries only:

$$
\log p(X^{obs}\mid Z,\Lambda,\Psi) = \sum_{l}\sum_{i}\sum_{j: M_{ilj}=1}\log N(x_{ilj};\ \lambda_{lj}^\top z_i,\ \psi_{lj}).
$$

A blockwise-missing view is the case $M_{il} = 0$: the sample contributes nothing
to view $l$ and its $z_i$ is informed by the other views and $y$. Implementation:
`dist.Normal(mu, sd).mask(M_l).to_event(1)` with missing entries set to 0 in `X_l`
(the value is never used but must be finite). The minibatch plate scaling is
unchanged; per-feature effective sample sizes differ, which the likelihood
already accounts for.

Extending to a missing outcome (samples with omics but no $y$, semi-supervised) is
the same mask on the `y` site; include it, it is one line and useful for TCGA.

- **Preprocessing.** `process_data` currently assumes complete matrices:
  standardise with observed-entry means/SDs (`nanmean`), filter features by observed
  count (drop features observed in < 20% of samples) and observed variance. SVD
  initialisation: soft-impute (iterative SVD on the observed entries) instead of
  plain SVD.
- **Closed-form prediction with missingness.** Per test sample $i$ with observed
  set $O_i$:
  $A_i = I + \sum_l \Lambda_{l,O_i}^\top\Psi_{l,O_i}^{-1}\Lambda_{l,O_i}$,
  $E[z_i\mid x_{O_i}] = A_i^{-1}\sum_l\Lambda_{l,O_i}^\top\Psi_{l,O_i}^{-1}x_{l,O_i}$.
  One $K\times K$ solve per sample, cheap. Group samples by pattern for blockwise
  missingness. Imputation of a missing entry: $\lambda_{lj}^\top E[z_i]$.
- **Validity.** MAR here means missingness may depend on observed $x$, $w$ (§2) or
  $y$, not on the missing values. The simulations include one MNAR cell to show what
  happens when it fails, labelled as outside the guarantee.

### Data-generating process

Complete controlled data (one relevant factor) are drawn first, then masked.

- **Entry-wise.**
  - MCAR: each entry missing with probability $\pi$.
  - MAR: in views 2..L, $\mathrm{logit}\,P(M_{ilj}=0) = a_\pi + b\,\bar x_{i1}$,
    where $\bar x_{i1}$ is a summary of the always-complete view 1 (or a covariate);
    $a_\pi$ calibrated to the target rate. Missingness then correlates with the
    factors, which is where complete-case and mean imputation go wrong.
  - MNAR (sensitivity): $P(\text{missing})$ increasing in $x_{ilj}$ itself
    (detection-limit style, as in proteomics/methylation).
- **Blockwise.** Each sample misses view $l$ with probability $\rho_l$; every sample
  keeps at least one view. Patterns: random; monotone (view 3 missing for a block of
  samples, as in TCGA platforms added later); MAR blockwise ($P$(view 3 missing)
  depends on $y$ or on view 1).
- **Where the signal lives.** The relevant factor's support is either spread over
  all views (default) or only in the view that goes missing (worst case).

### Scenarios (2026-11-19 plan: entry-wise and blockwise together)

Data: `generate_factor_data_shared_multifactor` with $m = 1$, rescale_to_target = TRUE,
then an `apply_missingness()` post-step; the complete data are saved alongside, so the
complete-data fit is always available as the reference. Train and test sets get the
same mechanism unless stated.

| | Missingness | Levels |
|---|---|---|
| **M1. Entry MCAR** | entry-wise, all views | $\pi \in \{0.1, 0.3, 0.5\}$ |
| **M2. Entry MAR** (main entry-wise) | entry-wise in views 2-3, logit on $\bar x_{i1}$ | $\pi \in \{0.1, 0.3, 0.5\}$, $b \in \{1, 2\}$ |
| **M3. Blockwise** (main blockwise) | whole views: random, monotone, MAR on $y$ | $\rho \in \{0.2, 0.4\}$; signal spread over all views vs only in the view that goes missing |
| **M4. Test-time missing view** | training complete, each test sample misses one view | view 1, 2, 3 (reuses the complete-data fits: no new training) |
| **M5. Combined** | M2 ($\pi = 0.1$, $b = 1$) + M3 random ($\rho = 0.2$) | TCGA-like |
| **M6. MNAR** (sensitivity, outside the MAR guarantee) | entry-wise detection limit: $P$(missing) rises with $x_{ilj}$ | $\pi = 0.3$ |
| **M7. Missing $y$** | 30 % of training $y$ missing, MCAR and MAR on view 1 | semi-supervised |

Grid: $n \in \{100, 200, 500\}$, $c \in \{1, 3, 10\}$, $P = 600$ for every scenario and
also $P = 3000$ for the main ones (M2, M3); 10 replicates; test sets of 100. Cells: M1 27,
M2 108, M3 216, M4 27 (prediction only), M5 9, M6 9, M7 18 = **414 cells, 4140
datasets** (3870 with training).

**Methods.** VIPER with the masked likelihood (closed-form per-pattern prediction and
local inference); VIPER complete-case (blockwise: drop samples missing any view;
entry-wise: drop features with any missing entry); VIPER on mean-imputed data;
soft-impute + PCA5 / PCA15 + OLS; **MOFA2** (handles NA natively; the main competitor);
ridge on mean-imputed stacked views; the complete-data VIPER fit (upper reference).

**Metrics.** Test outcome MSE (primary; on the test set with its missingness, and on the
complete test set); exact excess risk against the **pattern-specific oracle** $R^*_O$
(diagnostic; per pattern for blockwise) and the gap to the complete-data oracle (the cost
of missingness itself); imputation RMSE on masked entries (truth known); $\hat\kappa^2$;
95 % coverage; covariance error; runtime.

**Code.** `handler.py` (dict batches carrying `M`, §0.1; needed here first),
`multiview_shared.py` (`.mask(M_l)` on the `X_l` sites in training and prediction, mask on
`y`; nothing-switched-on path bit-identical), `run_methods.process_data` (NaN-aware
standardisation and filters, soft-impute SVD init), `viper_predict.py` (per-pattern
$A_O$), `risk_metrics.py` (pattern-specific oracle), `R/sim_methods_missing.R`
(`apply_missingness()`), `fit_mofa.R` (pass NA through), runner `sim_run_missing.py`.

**Implemented (2026-12-08).** Grid and mechanisms as settled with the user on 2026-12-08,
for both the Gaussian outcome (`python/sim_run_missing.py`) and the right-censored
log-normal AFT outcome (`python/sim_run_missing_survival.py`, survival data S1 random
censoring 0.3), 384 tasks each (cells n {100, 200, 500} x P {600, 3000} x c {1, 3, 5, 10}; c = 5
added 2026-12-10 to see where MOFA starts finding the factor, between c = 3 and 10) (`cluster/submit_missing{,_survival}.slurm`):
- Real-data framing: view 1 = genomics, always observed; views 2 (methylation) and 3
  (proteomics) have missing entries and/or whole views missing. **Missingness never
  depends on $y$** (not observed at test time): the earlier blockwise "MAR on $y$" pattern
  is dropped.
- MAR drivers, both functions of the sample's genomics only (`python/missingness.py`): a
  *risk* score (view-1 best linear predictor of $z^\top\beta$; correlation ~0.8 with the
  relevant factor) and a *purity* score (view-1 posterior mean of the strongest nuisance
  factor; ~0 correlation with the relevant factor). The risk score is the hard case for
  mean imputation and complete cases; the purity score shows whether any damage comes from
  missingness itself.
- M0 complete + M4 test-time missing view (view 2, 3 or both missing
  for every test sample; scored on the complete-data fits, no new training).
- M2 missing entries in views 2-3, $\pi$ {0.1, 0.3, 0.5} x driver {risk, purity},
  per-feature base rates $q_j \sim$ Beta$(4\pi, 4(1-\pi))$, driver slope 1.5.
- M3 whole views 2 / 3: random, monotone, MAR on the risk score; $\rho$ {0.2, 0.4}.
- M5 M2 ($\pi$ 0.1, risk) + M3 random ($\rho$ 0.2). M6 MNAR sensitivity: proteomics
  detection limit, $\pi$ 0.3, pure and with one third random.
- References: the complete-data fit (M0, same replicate) and the existing pipeline (missing
  entries filled with the training means before centring, no masks: `viper_meanimp`).
  Complete-case VIPER for blockwise (M3) only: with missing entries no sample is complete.
- MOFA two ways: with NA (MOFA's own missing-data handling; `mofa`, `mofa_aft`) and on
  mean-imputed data (`mofa_meanimp`, `mofa_meanimp_aft`), each with its fit time
  (`mofa_fit_time`) to compare runtimes.
- **Deferred (2026-12-10), return to later: outcome signal in one view only.** A "view 3
  signal" arm (the single outcome factor loads only on proteomics, `support_views =
  list(3)`; data in `sim/data/multi_view_shared_missing/signal_view3{,_surv}/` from
  `R/generate_missing_data.R [--survival]`) was dropped from the grid (126 tasks per
  outcome: M0/M4 and the six M3 levels); it is the case where missing views remove the
  outcome information. The runners keep its loaders (`sim_run_missing.SIGNALS`). Before
  bringing it back: the risk driver is identically 0 there (genomics carries no outcome
  information), so blockwise MAR needs another driver (e.g. purity). Related: the
  multi-factor study's view-restricted scenario C (§2), also not run yet.

Code differences from the plan above:
- No dict batches: the masks are attributes of the model (`obs_mask_list` for training,
  `obs_mask_pred_list` for local inference; `(n, p_l)` bool per view), indexed by
  `batch_idx` inside the model like the scores. `process_data` attaches them to the
  subsets (`subset.obs_mask_list`) and `train_model` / `train_model_locally` hand them on,
  so `handler.py` is unchanged and the complete-data path is bit-identical
  (`tests/test_shared_refactor_equivalence.py`, `tests/test_missing_data.py`).
- The closed-form shape of $q(\psi_{lj})$ is $a_\psi + n_{lj}/2$ with $n_{lj}$ the
  observed entries of feature $j$.
- SVD start: iterative rank-$k$ SVD imputation (`run_methods.impute_svd`), not soft-impute.
- Missingness is applied in Python to complete data; the view-3-signal data come from
  `R/generate_missing_data.R` (`--survival` for the survival arm).
- Pattern-specific oracle: `risk_metrics.oracle_masked` (prediction and $R^*_O$ per
  sample); per-method exact risk is not computed under missingness (test MSE is primary).
- Missing $y$ (M7) is not implemented yet.

---

## 4. Right-censored outcome

### Current state (what is there, what is missing)

`outcome="censored"` exists in `multiview_shared.py`: Weibull likelihood for events,
$\log S$ factor for censored samples, Gamma prior on the concentration. `handler.py`
passes the indicator (batch `[idx, X.., event, y]`) and `sim/python_survival.qmd` has a
training loop and sksurv metrics.

**Fixed 2026-11-18** (Gaussian path still bit-identical, `tests/test_shared_refactor_equivalence.py`;
censored path checked by `tests/test_censored_outcome.py`, dense and MGP, validation on,
shared defaults unchanged: intercept recovered, test linear predictor r = 0.99, C ≈ 0.78):

1. **Intercept.** Scale is now $\exp(\beta_0 + z^\top\beta)$, $\beta_0 \sim N(0,
   \texttt{sigma\_intercept}^2)$ (default 10), guide Normal started at
   `intercept_init` (pass the mean of $\log y$). `outcome_structure` stays $z^\top\beta$.
1b. **Local inference.** The latent `y_pred` sample put $\log p(y_\text{pred})$ into the
   local ELBO; for a reparameterised Weibull draw that is $-\log(\text{scale}) +$
   const, which drives $z^\top\beta \to -\infty$ (underflow, support errors, NaN
   `loc_Z_pred`). `y_pred` is now drawn outside the ELBO (`torch.no_grad`) and recorded
   with `pyro.deterministic`, so $Z_\text{pred}$ comes from the views alone and
   `Predictive` still returns posterior predictive times. (The Gaussian `y_pred` term
   has zero gradient in $z$, so that path was left unchanged.)
1c. **Concentration guide.** The Gamma($a_\text{weibull}, b_\text{weibull}$) guide start
   was so wide that draws of large $k$ gave huge $(y/\text{scale})^k$ gradients: $k$
   collapsed to ≈ 0.2 under AdagradRMSProp even with the true $Z$, and Adam went to NaN.
   The guide is now LogNormal(loc, scale) started at $k = 1$, scale 0.1 (params
   `loc_log_weibull_concentration`, `scale_log_weibull_concentration`); the prior is
   still Gamma.
2. **Naming.** `cens` renamed `event` (1 = event observed, 0 = censored).

Still to do (2026-11-19 plan; **log-normal AFT only**, per the decisions below; the
Weibull branch stays as fixed but is not simulated):

### Model: `outcome="lognormal_aft"`

$$
\log T_i = \beta_0 + z_i^\top\beta + \sigma_y e_i,\quad e_i\sim N(0,1),\qquad
\ell_i = \delta_i \log N(\log y_i;\mu_i,\sigma_y^2) + (1-\delta_i)\log\Phi\!\Big(-\frac{\log y_i-\mu_i}{\sigma_y}\Big),
$$
$\mu_i = \beta_0 + z_i^\top\beta$ (the $-\log y_i$ Jacobian of events is constant and dropped).

- **It is the Gaussian model on $\log T$ with censoring.** Same $\beta$ prior, same
  $\sigma^2_y\sim\mathrm{InvGamma}$, plus an intercept $\beta_0\sim N(0,10^2)$. Event
  terms: `Normal(mu, sigma_y)` with `obs=log y` under `mask(event == 1)`; censored terms:
  `pyro.factor` of `log_ndtr(-(log y - mu)/sigma_y)` under `mask(event == 0)`.
- **Preprocessing.** $\log y$ centred and scaled by the mean and sd of all training
  $\log y$ (event and censored alike; a fixed affine map, undone at prediction), so the
  intercept prior and the `outcome_weight` scale match the Gaussian model.
- **Guide.** $q(\sigma^2_y)$ is no longer conjugate under censoring: shape and rate are
  trained (no closed-form shape for this factor only; the other closed-form shapes still
  hold, see `conjugate_guide_shapes.tex`). $q(\beta_0)$ Normal, started at 0.
- **Prediction.** $y$ is unobserved at test time, so $q(z\mid x)$ is exactly the Gaussian
  outcome's: closed-form $m_z$, $\mathrm{cov}_z$ (`viper_predict.closed_form_scores`), and
  the predictive for $\log T$ is Normal with the same mean/variance formula plus
  $\beta_0$. Survival is closed form:
  $S(t\mid x) = 1-\Phi\big((\log t-\hat\mu)/\sqrt{v}\big)$, no Monte Carlo. Local SVI uses
  the package local-inference defaults; `y_pred` is recorded outside the ELBO as for the
  Weibull fix.
- **Checks before simulating.** (i) With no censoring the model is the Gaussian model on
  standardised $\log y$ plus an intercept: on uncensored data its test MSE on $\log T$
  must match the Gaussian VIPER's to within replicate noise (and the Gaussian path stays
  bit-identical, equivalence test). (ii) A unit test like `test_censored_outcome.py`:
  recovery of $\beta_0$, $\sigma_y$, the linear predictor, validation on.

### Data-generating process

`generate_factor_data_shared_multifactor` (rescale_to_target = TRUE; $m = 1$ for the
single-factor scenarios, the two-factor strong + weak design for S5), with the outcome on the log-time
scale: $\log T_i = \beta_0 + \sum_r\beta_r z_{ik^*_r} + \sigma_y e_i$, signal variance 1,
$\sigma^2_y = 1/\mathrm{SNR}_y = 0.5$, $\beta_0 = 3$. Then censoring, applied after the
complete outcome is drawn (the uncensored $T$ is saved, train and test):

- **Random:** $C_i\sim\mathrm{Exp}(\gamma_c)$, $\gamma_c$ by bisection to the target rate.
- **Random + administrative:** the above plus end of follow-up at the 90th percentile of
  $T$ (realistic; caps the observable range).
- **Covariate-dependent:** $\log\gamma_{c,i} = a + b\,\bar x_{i1}$ ($\bar x_{i1}$: mean of
  view 1), $a$ calibrated to the rate. Non-informative given $x$, so the likelihood is
  still valid, but Harrell's C is biased (Uno's C is not).
- **Misspecified error:** $e_i$ standard min-Gumbel (Weibull truth) or logistic
  (log-logistic truth), rescaled to unit variance so the signal share is unchanged.

### Scenarios

| | Truth / censoring | Levels |
|---|---|---|
| **S1. Correct model** (main) | log-normal, random | rate $\in \{0, 0.3, 0.6, 0.8\}$ |
| **S2. Administrative** | log-normal, random + administrative | rate 0.3, 0.6 |
| **S3. Misspecified error** | Weibull, log-logistic truth; random | rate 0.3, 0.6 |
| **S4. Covariate-dependent censoring** | log-normal | rate 0.3, 0.6 |
| **S5. Two relevant factors** | log-normal, two-factor strong + weak design ($\omega_2 = 0.5$) | rate 0.3, 0.6 |

Grid: $n\in\{100, 200, 500\}$, $P\in\{600, 3000\}$, $c\in\{0.6, 1, 3, 10\}$ (24 base
cells), 10 replicates, test sets of 200 (survival metrics need events; at $n = 100$ and
80 % censoring the training set has about 20 events). Cells: S1 96, S2 48, S3 96, S4 48,
S5 48 = **336 cells, 3360 datasets**.

**Primary metric: test MSE on the true $\log T$.** In simulation the uncensored test
times are known, and the model is linear-Gaussian on $\log T$, so test MSE and exact
risk $R(b,c)$ on $\log T$ (`risk_metrics`, unchanged) are defined exactly as in the
Gaussian study: results line up with the single-factor grid, and censoring shows up as
lost information on $y$. Survival metrics on the observed (censored) test data are
secondary: Uno's C (truncated at the 80th percentile of follow-up), integrated Brier
score (IPCW) and time-dependent AUC at the event-time quartiles (sksurv), calibration
slope of $\hat\mu$, 95 % coverage of $\log T$ on events. Oracle rows: the true linear
predictor $\beta^\top E[z\mid x]$ (population $b^*$) and known-$z$.

**Theory to check.** The per-sample Fisher information about $\mu_i$ falls with
censoring (it is $\sigma_y^{-2}$ for an event and less for a censored time), so the
outcome's pull on $z$ weakens; any supervised advantage near $g\approx\sqrt\gamma$ should
shrink as the rate rises, and at 0.8 VIPER should approach the unsupervised fit.

**Methods.** VIPER log-normal AFT (closed-form and local-inference prediction); VIPER
Gaussian on $\log y$ ignoring censoring (naive); VIPER Gaussian on events only;
PCA5 / PCA15 + log-normal AFT (censored-normal MLE, scipy); PCA5 + Cox, MOFA2 + Cox
(sksurv `CoxPHSurvivalAnalysis`); Cox elastic net on stacked views (sksurv
`CoxnetSurvivalAnalysis`, CV); oracle. For the Cox methods only the survival metrics
apply (no $\log T$ prediction).

### Pipeline, start to finish, and what changes for censored outcomes

Model branch done 2026-11-19: `outcome="lognormal_aft"` in `multiview_shared.py` (prior
and likelihood in `_model_globals_and_obs`, guide in `_guide_globals`, prediction in
`_predict_obs`). `python/tests/test_lognormal_aft.py` passes for dense and MGP (45 %
censored: intercept and $\sigma_y$ recovered, test linear predictor r = 0.994, test MSE on
the true log T 0.392 vs oracle 0.395; without censoring it matches the Gaussian model on
log T to 1–2 %); the equivalence test (Gaussian path bit-identical) and the Weibull test
still pass. The model takes `y` = standardised log time and `event`; the pipeline does
the log and the standardisation.

| Step | Gaussian study today | Change for `lognormal_aft` | File |
|---|---|---|---|
| 1. Simulate | R generator → train/test RDS with `X_l`, `y`, true $\Lambda,\beta,\sigma_y^2$ | post-step on the multi-factor generator: log T on the log scale, censoring mechanism, error distribution; saves observed time `y`, `event` and the true `T` (train and test). Existing generators unchanged | new `R/sim_methods_survival.R`, `R/generate_survival_data.R` |
| 2. Load | `run_methods.load_rds` | none (extra fields come through) | — |
| 3. Preprocess | `process_data`: standardise each view with training means / sds, standardise `y`; `TensorDataset(idx, X_1..X_L, y)` | for `lognormal_aft`: `y` → log time, standardised with the training mean / sd of all log y (events and censored); dataset `(idx, X_1..X_L, event, y)` (the layout `handler.py` already uses for censored data). Default path unchanged | `run_methods.py` |
| 4. Train | `train_model`: `with_defaults`, SVD init on the views (`tensors[1:-1]`), `SupMultiviewShared(k, dense, outcome_weight)`, `ModelHandler` SVI, avg_param_change stop | pass `model_config["outcome"]` to the model (today it is never passed, so every fit is Gaussian); SVD init on the views only (exclude the event column); handler: treat `lognormal_aft` like `censored` when unpacking batches (one condition) | `run_methods.py`, `handler.py` |
| 5. Test scores | closed form (`viper_predict.closed_form_scores`); local SVI (`train_model_locally`, local defaults) | scores: none ($y$ is not used at test time). Prediction: add the intercept; predictive log T is Normal with the Gaussian formula; survival $S(t\mid x)=1-\Phi((\log t-\hat\mu)/\sqrt v)$, mapped back to the time scale with the step-3 standardisation. Local SVI unchanged | `viper_predict.py` |
| 6. Score | `score_methods`: test MSE, exact risk, κ², UQ, cov error for VIPER, PCA, MOFA, ridge, enet | primary: test MSE / exact risk on the true standardised log T (`risk_metrics` unchanged, given the log-scale truth). Secondary: Uno's C, IBS, time-dependent AUC (sksurv), calibration slope, coverage of log T on events. Baselines: PCA5/15 + log-normal AFT (censored-normal MLE), PCA5 / MOFA + Cox, Coxnet, VIPER Gaussian on log y (naive), VIPER Gaussian on events only | new `survival_metrics.py` |
| 7. Run | `sim_run_controlled_study.py`, one CSV per cell, Hoffman2 array | same pattern | new `sim_run_survival.py`, `cluster/submit_survival.slurm` |

Steps 3–5 edit files the "Model Improvements + TCGA Analysis" session also edits; each
change is a new branch behind `outcome="lognormal_aft"` (the Gaussian default path stays
bit-identical; the equivalence test's pipeline part checks it).


**Built 2026-11-19.**
- Pipeline (each change only for `outcome="lognormal_aft"`, written atomically while the
  other session's fits were running): `run_methods.process_data(..., outcome=)`,
  `_build_model` passes `outcome`, `train_model` SVD init on the views only;
  `handler.py` unpacks `lognormal_aft` batches like censored ones; `viper_predict`
  adds the intercept when the fit has one. Check: `process_data` → `train_model` →
  closed form → `train_model_locally` on a controlled dataset is bit-identical to the
  pre-edit copies (datasets, losses, param stores, predictions); equivalence test,
  `test_censored_outcome.py` and `test_lognormal_aft.py` pass.
- Data: `R/sim_methods_survival.R` (`add_survival_outcome`: log T on the multi-factor
  generator, normal / Weibull / log-logistic errors from one uniform draw, censoring
  random / administrative / view-1-dependent calibrated by Monte Carlo bisection),
  `R/generate_survival_data.R` (336 conditions, common random numbers across S1–S4
  within a cell), `R/check_survival_generator.R` (error moments, log T variance,
  censoring within 0.015 of target on 40 000 samples, view-1 dependence, shared base
  data): all pass.
- Metrics and baselines: `python/survival_metrics.py` (Uno's C, Harrell's C, IBS,
  time-dependent AUC via sksurv, with test follow-up censored just below the largest
  training time for the IPCW metrics; censored-normal MLE with analytic gradient,
  checked against a numerical gradient and on simulated data; Cox; CV elastic-net Cox).
- Runner `python/sim_run_survival.py`, job `cluster/submit_survival.slurm` (Slurm, 336 tasks).
  Smoke runs (rep 1) of S1 at censoring 0 and 0.3, S4 0.6 and S5 0.6 at n100 P600 c1
  completed with every method scored (~4–5 min each at low priority); no results are
  read from them.
---

## Order and dependencies

| Step | Model change | Depends on | Size |
|---|---|---|---|
| Controlled study (single-factor rerun + two-factor strong + weak + rescaled single-factor + high-PVE + weak) | none | — | ready: `cluster/submit_controlled_study.slurm`, 378 tasks (arm `single` dropped 2026-11-26) |
| 4. Censored, log-normal AFT | `lognormal_aft` branch; censored pipeline | — | medium; 336 cells |
| 0a. Dict batches | handler only | — | small; needed by 3 |
| 3. Missing data | mask on `X_l`, `y`; NaN-aware preprocessing; per-pattern prediction | 0a | medium–large; 414 cells |
| 2. Covariates | on hold | — | — |

Steps 2, 3 and 4 all edit `multiview_shared.py`; do them one at a time. After the
refactor each extension goes into the shared helpers: `_model_globals_and_obs`
(training likelihood), `_guide_globals` (guide factors, training and prediction),
`_predict_obs` (prediction likelihood). Each is written once rather than four times.
The equivalence test is the "nothing switched on" regression check.

## Decisions (2026-11-18)

1. **§1:** the two-factor strong + weak study first (row B of the §1 table). Equal-weak
   and dilution second; view-restricted and overlap only if strong + weak shows a VIPER
   advantage somewhere.
2. **§3 missing data:** entry-wise and blockwise together from the start.
3. **§2 covariates:** simulations on hold while the user revisits the section; no
   covariate code yet.
4. **§4 survival:** log-normal AFT only for the study; the Weibull branch stays as fixed on
   2026-11-18 but gets no simulations. No Cox / piecewise exponential for now.
5. **0a dict batches:** deferred until missingness (§3), the first step that needs them.
   The two-factor study needs no change to `handler.py`, `run_methods.py` or `multiview_shared.py`.

6. **`rescale_to_target = TRUE` for every extension study** (the two-factor strong + weak
   study, the other multi-factor designs, missingness, survival). Each relevant factor's support
   loadings are rescaled so that the realised strength equals the target exactly.
   Without it the realised $g$ is a sum of $s$ squared $N(0, a^2)$ draws: for supports
   of $s \le 7$ features a typical replicate is 40–70 % off target (range 0–3.9×), and
   at $s = 1$–$2$ the mean is about half the target, so results by $c$ are unreliable
   exactly where the weak factor matters. It is the default of
   `generate_factor_data_shared_multifactor`; `R/generate_multifactor_data.R` stops if
   any replicate has `g_true` ≠ `g_target`, and `R/check_multifactor_generator.R`
   re-checks every generated file. The no-regression baseline is unaffected: it reruns
   the existing single-factor datasets to check that the pipeline reproduces
   `grid_default` exactly.
7. **n = 100 in the survival and missing-data grids** (decided 2026-11-19), for
   comparability with the single-factor grid.
8. **Survival misspecification:** Weibull and log-logistic error truths (S3) to start.

## Open decisions

1. Covariates (on hold): include the optional covariate-dependent factor mean?

## Two-factor strong + weak study: implementation (2026-11-18)

- `R/sim_methods_multifactor.R`: `generate_factor_data_shared_multifactor` / `_testing`
  (vector `g_target`, fixed shares `omega`, `support_views`, `rescale_to_target`
  default TRUE; `overlap` not yet). Signal variance 1, $\beta_r = \pm\sqrt{\omega_r}$,
  $\sigma_y^2 = 1/\mathrm{SNR}_y$.
- `R/check_multifactor_generator.R`: per-factor $g$, disjoint supports, block-diagonal
  $G$, $\beta_r^2 = \omega_r$, $\mathrm{Var}(y)$, `support_views`, oracle $R^*$ vs
  empirical, and `g_true` = `g_target` in every generated file. All pass.
- `R/generate_multifactor_data.R`: 162 cells (the single-factor (n, P, c) cells × three
  $\omega_2$; matched 2026-11-19) × 10 reps →
  `sim/data/multi_view_shared_multifactor/B/`, with `RESCALE <- TRUE`. Replicate 1 of
  every cell is generated (data from an earlier unscaled run were deleted, with its
  smoke-test results).
- `python/sim_run_shared_multifactor.py`: VIPER exactly as `controlled_grid_default.py`
  (defaults from `with_defaults`, k = 15, seed = rep), MOFA, `score_methods`, plus
  `viper_scores_ols` (§0.4), per-factor `kappa2_strong` / `kappa2_weak` /
  `kappa2_rel_mean`, UQ and covariance error. One CSV per cell under
  `sim/results/integration_shared_multifactor/B/scores/`.
- No-regression check: `--baseline` runs the same pipeline on the single-factor
  controlled data (reps 1–3, c of the two-factor study); `--baseline-compare` compares it with
  `grid_default/scores.csv` cell by cell. The first dataset (n100 P600 c1 rep 1)
  matched exactly for every method, VIPER included (same stop epoch).
- `cluster/submit_multifactor_B.sh`: SGE array, one task per cell, generates its data
  then fits.
- Already in place and reused: `risk_metrics.oracle` / `kappa2_hat` take any $\beta$
  (0c); the theory curve $\sigma_y^2 + \sum_r\beta_r^2/(1+g_r\kappa_r^2)$ needs only
  `theory_kappa2_*` per factor at analysis time.

## Controlled study for the cluster (2026-11-19)

The single-factor grid rerun (with the new local-inference defaults) and the two-factor
strong + weak study run as
one study: `python/sim_run_controlled_study.py`, `cluster/submit_controlled_study.slurm`
(Hoffman2 Slurm, 378 tasks, one cell per task: 162 two-factor, 54 single-factor on
rescaled data, 162 high-PVE + weak). Arm `single` (the unscaled single-factor data) was
dropped from the array on 2026-11-26: arm `single_factor` covers the same cells with the
strength on target. It is run only for the no-regression check against `grid_default`.
Runtime: every VIPER row's `runtime` is the training fit (`fit_time`) plus the method's
own step (local inference, MC draws, OLS), as MOFA's includes its fit. Setup and submission: `cluster/README_hoffman2.md`.

- Arm `single`: the existing single-factor datasets, n × P {600, 3000} × 7 c, reps 1–10,
  plus P = 10000 × c {0.3, 1, 3, 10}, reps 1–3. Unscaled data, so the closed-form and
  baseline rows on reps 1–3 must equal `grid_default/scores.csv` exactly (`--compare`);
  this replaces the separate `--baseline` check.
- Arm `two_factor`: one strong ($g_1 = 10\sqrt\gamma$) and one weak ($g_2 = c\sqrt\gamma$)
  relevant factor, rescaled, on the same (n, P, c) cells as the single-factor arm
  (c ∈ {0.3, 0.6, 1, 1.5, 2, 3, 10} at P = 600 / 3000; c ∈ {0.3, 1, 3, 10} at P = 10000)
  × $\omega_2$ ∈ {0.25, 0.5, 0.75} = 162 cells × 10 reps (about 1.6 GB per replicate of
  the whole grid), data generated by each task
  (`sim/data/multi_view_shared_multifactor/two_factor/`).
- New per dataset: local inference with the package local defaults (training-sd start,
  warm-up, score-change stop, window mean) and its per-epoch trajectory (distance of the
  test score means and sds from the closed-form optimum) in `local_traj/`; a
  `viper_local` row (MSE, coverage, local epochs and time); `viper_scores_ols`; per-factor
  κ². MOFA is refitted per dataset (reproduces the saved fits exactly).
- Checked on n100 P600 c1 rep 1: all 8 closed-form and baseline rows identical to
  `grid_default`; local inference stopped at 325 epochs with score means 4.6 % and sds
  6.4 % from the closed-form optimum (the figures of the local-defaults study);
  test MSE 1.109 vs 1.114 closed form.
- Superseded by it: `python/sim_run_shared_multifactor.py`,
  `cluster/submit_multifactor_B.sh`, `sim/results/integration_shared_multifactor/`
  (one baseline dataset), kept until the user OKs deleting them.

## High-PVE + weak study (scenario F): implementation (2026-11-24)

Why: in every other design the predictive factors are small. Even the "strong" factor of
the two-factor study ($g_1 = 10\sqrt\gamma$) explains only 0.3–2.7 % of the variance
against 12–16 % for each nuisance factor (computed from the generated data), so no study
had a high-PVE predictive factor, and a factor-selection rule could not be checked on
"high PVE and $\beta \ne 0$" against "low PVE and $\beta \ne 0$".

- **Generator.** `generate_factor_data_shared_multifactor(..., omega_nuis)`
  (`R/sim_methods_multifactor.R`): a $K_{nuis}$-vector of signal shares on the nuisance
  columns, $\beta_k = \pm\sqrt{\omega_{nuis,k}}$, with
  $\sum\omega + \sum\omega_{nuis} = 1$ (signal variance 1, $\sigma_y^2 = 0.5$). The
  default (all zero) draws no extra random numbers: the earlier designs are reproduced
  exactly (checked against the single-factor and two-factor files on disk).
  `beta_weights` now marks every column with $\beta \ne 0$ (identical to before when
  `omega_nuis` is zero). `R/check_multifactor_generator.R` check 3b: $\beta^2$ shares,
  $\mathrm{Var}(y) = 1.5$, PVE of the large predictive factor ~0.15 and of the weak one
  < 0.01, and the exact reproduction. All checks pass.
- **Design.** Nuisance column 1 (dense loadings on ~75 % of the features outside the weak
  factor's support, sd 1) predicts $y$ with share $1 - \omega_2$; one weak factor
  ($g = c\sqrt\gamma$, own support, rescaled to target) with share $\omega_2$; three
  nuisance factors with $\beta = 0$; $K = 5$, $K_{fit} = 15$. The 162 cells of the
  two-factor study ((n, P, c) × $\omega_2 \in \{0.25, 0.5, 0.75\}$), 10 replicates.
- **Data.** `Rscript R/generate_multifactor_data.R --highpve [--only n,P,c,w] [--reps ...]`
  → `sim/data/multi_view_shared_multifactor/high_pve/`, seeds
  `20261124 + 100000 i_n + 10000 i_P + 1000 i_w + 100 i_c + rep`.
- **Runner.** Arm `high_pve` of `python/sim_run_controlled_study.py` (tasks 217–378; data
  generated by the task). Same pipeline as the other arms, plus the per-factor tables of
  `python/factor_selection_diag.py` (step 9, without refits). In the score rows
  `kappa2_strong` is the large predictive factor and `kappa2_weak` the weak one; in the
  factor tables `relevant_0` is the large and `relevant_1` the weak predictive factor.
- **Cluster.** `cluster/submit_controlled_study.slurm` has `--array=1-378`; the new
  study alone is `sbatch --array=217-378 cluster/submit_controlled_study.slurm`.
- **Smoke test** (n100 P600 c1 $\omega_2 = 0.5$, rep 1, 100 s): VIPER recovers the large
  predictive factor ($\kappa^2$ 0.98, PVE 0.14, $|z|$ 9.6) and half of the weak one
  ($\kappa^2$ 0.49); MOFA recovers the large one (0.99) and not the weak one (0.00).
  Test MSE: oracle 0.42, elastic net 0.56, VIPER 0.59, MOFA 0.65.

## Per-factor diagnostics and the rescaled single-factor arm (2026-11-22)

- Arm `single_factor` (tasks 217–270): the single-factor grid on data whose relevant
  factor has exactly the target strength ($m = 1$ design of `generate_multifactor_data.R
  --single`, $\beta = \pm1$, $\sigma_y^2 = 0.5$). The old single-factor data miss the
  target badly at small $c$ (realised $g$ 0–3.9× target at $c = 0.3$, 0.2–2× at
  $c = 0.6$).
- Step 9 (`python/factor_selection_diag.py`): per fitted column of VIPER, MOFA and PCA15,
  as fitted and varimax: PVE, loading concentration and view shares, strength, $E_q[\tau]$,
  $\beta$ and its sd, x-only agreement and t, held-out association, test MSE without the
  column, and the truth (share on each predictive direction and on the nuisance span,
  correlation with each true score), plus the arrays to recompute anything. Permuted-$y$ and
  subsample refits are diagnostics only and off by default (`--extra-fits`): a real
  analysis cannot afford them.
- Interim results (50 datasets, P = 10000 and P = 3000 n = 500): `python/single_factor_interim.py`,
  figures `sim/exploration/figures/single_factor_*.png`.

## Mean-field $\beta$ overconfidence and possible guide changes (2026-11-24; not implemented)

**Observation** (50 datasets of arm `single_factor`). Columns with no true factor get
$|\beta|/\mathrm{sd}$ up to 32 (175 of 512 above 1.96; 19 % above 1.96 even in fits to a
permuted outcome). These are columns whose loadings have collapsed (PVE ~$10^{-4}$); their
training score means correlate up to 0.98 with the outcome residual left by the other
columns, and $|z|$ tracks that correlation (r = 0.85). Regressing $y$ on the score means
gives even larger t values, so the interval is not too narrow *given* the scores: the scores
themselves are fitted to $y$. The x-only scores $E[z \mid x]$ agree 0.97–0.99 with the
training scores, so the loadings follow as well ($P \gg n$). Data:
`sim/results/controlled_study/single_factor/analysis/beta_overconfidence.csv`.

**Derivation** (mean-field stationary conditions; own derivation from the standard
coordinate-ascent updates, Bishop 2006 ch. 10). Model
$z_i \sim N(0, I)$, $x_i \mid z_i \sim N(\Lambda z_i, \Psi)$,
$y_i \mid z_i \sim N(\beta^\top z_i, \sigma^2)$; guide
$q(\theta)\prod_i N(z_i; m_i, \mathrm{diag}\, s_i^2)$ with $q(\beta) = N(\mu, \mathrm{diag}\, v)$.
Under independence
$E[(y_i - \beta^\top z_i)^2] = (y_i - \sum_l m_{il}\mu_l)^2 + \sum_l (m_{il}^2 v_l + s_{il}^2\mu_l^2 + s_{il}^2 v_l)$.
Holding the other factors fixed, $q(z_{ik})$ is Normal with

- precision $a_{ik} = 1 + E[\sigma^{-2}](\mu_k^2 + v_k) + \sum_j E[\psi_j^{-1}]E[\lambda_{jk}^2]$,
- mean $m_{ik} = a_{ik}^{-1}\big[E[\sigma^{-2}]\mu_k r_{ik} + \sum_j E[\psi_j^{-1}]E[\lambda_{jk}](x_{ij} - \sum_{l\ne k}E[\lambda_{jl}]m_{il})\big]$,
  $r_{ik} = y_i - \sum_{l \ne k} m_{il}\mu_l$.

For a column with collapsed loadings ($E[\lambda_{jk}] \approx 0$) the x term vanishes:
$m_{ik} = E[\sigma^{-2}]\mu_k r_{ik}/a_k$, a scaled copy of the outcome residual.
$q(\beta_k)$ is Normal with precision $\pi_0 + E[\sigma^{-2}]\sum_i(m_{ik}^2 + s_{ik}^2)$ and
mean $E[\sigma^{-2}]\sum_i m_{ik} r_{ik}$ divided by that precision: the precision grows in
proportion to $n$, so the sd falls like $1/\sqrt n$. $\beta_k = 0$ and a non-zero solution
both satisfy these equations (not proved which has the higher ELBO; the fits land on the
non-zero one). SVI optimises the same ELBO over the same family, so it targets the same
stationary points.

Exact posterior for the same column: integrating $z_{ik}$ out,
$y_i \mid \text{rest} \sim N(\cdot, \sigma^2 + \beta_k^2)$. (i) The sign of $\beta_k$ is not
identified, so its exact marginal posterior is symmetric about 0 and an equal-tailed
interval always contains 0. (ii) $\beta_k^2$ trades off one-for-one with $\sigma^2$, so the
posterior does not concentrate as $n$ grows. Mean-field cannot represent either: it picks a
sign, treats the score as known, and reports a precision that grows with $n$ (the
dependence between $z_{ik}$ and $\beta_k$, identified only through their product, is exactly
what the factorisation drops; cf. variance underestimation under mean-field, Bishop 2006
§10.1.2, Turner & Sahani 2011; Nakajima & Sugiyama on VB matrix factorisation; citations
from memory, to be checked).

**Option 1: collapse the scores (Gaussian outcome only).**
$L_C(q_\theta) = \sum_i E_{q_\theta}[\log p(x_i, y_i \mid \theta)] - \mathrm{KL}(q_\theta \Vert p_\theta)$,
with $(x_i, y_i) \mid \theta \sim N(0, WW^\top + D)$, $W = [\Lambda; \beta^\top]$,
$D = \mathrm{diag}(\Psi, \sigma^2)$ (Pyro: `LowRankMultivariateNormal`). Current bound:
$L_{MF} = \sum_i\{E_{q_\theta}E_{q(z_i)}[\log p(x_i \mid z_i,\theta) + \log p(y_i \mid z_i,\theta)] - \mathrm{KL}(q(z_i)\Vert N(0,I))\} - \mathrm{KL}(q_\theta\Vert p_\theta)$.
For every $\theta$ and $q(z_i)$,
$\log p(x_i, y_i\mid\theta) = E_{q(z_i)}[\log p(x_i, y_i, z_i\mid\theta) - \log q(z_i)] + \mathrm{KL}(q(z_i)\Vert p(z_i\mid x_i, y_i, \theta))$,
so $L_C - L_{MF} = \sum_i E_{q_\theta}[\mathrm{KL}(q(z_i)\Vert p(z_i\mid x_i, y_i,\theta))] \ge 0$:
for the same $q_\theta$ the collapsed bound is tighter (the current $q(z_i)$ can depend
neither on $\theta$ nor have full covariance). Teh, Newman & Welling 2007; Hensman et al.
2012.

| | Current | Collapsed |
|---|---|---|
| Free parameters | globals + $2nK$ score parameters | globals only |
| Sampled per step | $\theta$ and $B\times K$ scores | $\theta$ only (lower-variance gradients) |
| Main cost per step | $O(BPK)$ | Woodbury $O(BPK + PK^2 + K^3)$ (same order at P = 10000, K = 15, B = 50) |
| Closed-form Gamma shapes | MGP $\delta,\rho$; $\psi$; $\sigma^2$ | MGP shapes unchanged; $\psi$, $\sigma^2$ no longer conjugate (shapes become free) |
| Test scores | local SVI (1–4 min) | closed form $E[z\mid x]$ |
| Training scores | free $m_i$ | exact conditional $N(A_y^{-1}(\Lambda^\top\Psi^{-1}x_i + \beta y_i/\sigma^2), A_y^{-1})$, $A_y = I + \Lambda^\top\Psi^{-1}\Lambda + \beta\beta^\top/\sigma^2$, averaged over $q_\theta$ |

Exact only for a Gaussian outcome. Probit and censored log-normal can be made conditionally
Gaussian by augmentation (a 1-D latent outcome per sample: Albert–Chib; truncated normal
for censored log-times), logistic by Pólya–Gamma; Weibull has no such route. Entry-wise
missing data make the marginal pattern-specific (more expensive).

**Option 2: x-conditioned score guide (any outcome likelihood).**
$q(z_i \mid x_i, \theta) = N(A^{-1}\Lambda^\top\Psi^{-1}x_i, A^{-1})$, $A = I + \Lambda^\top\Psi^{-1}\Lambda$
(the exact posterior of $z$ given $x$ alone); the outcome term by Monte Carlo for any
likelihood. No free scores to copy $y$: a collapsed column gets $q = N(0, 1)$ whatever $y$
is. Gap $= \sum_i E_{q_\theta}\,\mathrm{KL}(p(z_i\mid x_i,\theta)\Vert p(z_i\mid x_i, y_i,\theta))$,
small when $x$ says much more about $z$ than $y$ does (real factors). Cost: supervision of a
weak factor then flows only through the loadings; at $c = 0.6$ supervision mattered for
recovery, so this must be tested.

**Neither option** stops $y$ from entering the loadings through the outcome term when
$P \gg n$ (a property of the exact posterior too, held back only by the MGP prior), so
$\beta$ intervals may stay somewhat narrow; a full $K\times K$ covariance for $q(\beta)$ is
cheap to add with either. Suggested test (as an option, default unchanged): the 50
diagnostic datasets, judged on $z$ calibration by column type (target: $|N(0,1)|$ for
no-true-factor columns), recovery, MSE, coverage (may also help the under-coverage at
P = 10000), covariance error and clean runtime, against the current guide and the
baselines.
