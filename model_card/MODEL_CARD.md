# Model Card: compas-risk v4 (logistic regression + ThresholdOptimizer)

Format: Mitchell et al. (2019), *Model Cards for Model Reporting*.
All numbers are computed on the **test split** (n = 1584) and generated automatically
by `src/compas_fairness/model_card.py`.

## 1. Model details
- **Owners:** Mhamad Naser Dine, Marwa Zeineddine and Ali Srour, USJ – ESIB, MLOps course (Fall 2026), Project F1
- **Registered model:** `compas-risk`, **version 4**, alias **@champion** (MLflow run `019d37cc078f41bdb955412f750668c1`)
- **Model:** logistic regression on `age`, `priors_count`, `c_charge_degree`
  (race is **not** a feature), followed by Fairlearn **ThresholdOptimizer**
  (constraint: equalized odds, objective: balanced accuracy, `prefit=True`).
- **Inputs at prediction time:** `age`, `priors_count`, `c_charge_degree`, **`race`**
  (race is needed to choose the group-specific decision rule).
- **Output:** LR probability of two-year recidivism and a binary label (1 = high risk).
- **Code:** https://github.com/MhamadNaserDine/mlops-compas-fairness
- **Card generated:** 2026-11-27

## 2. Intended use
Educational: to show, on real data, that equalized odds and calibration cannot both hold
when base rates differ, and to measure the cost of enforcing one of them.
Intended users: course instructors and students.

## 3. Out-of-scope uses
- **Any real decision about a person**: pre-trial release, bail, sentencing, parole, policing.
- Populations other than Broward County, Florida (2013–2014), or other time periods.
- Groups other than African-American and Caucasian defendants (not evaluated).
- Use as the sole basis for any decision, even in research settings.

## 4. Training and evaluation data
- **Source:** ProPublica, *Machine Bias* (2016), `compas-scores-two-years.csv`,
  https://github.com/propublica/compas-analysis (no licence file; cited as source).
  SHA-256: `c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d`
- **Filters (ProPublica's standard):** `days_b_screening_arrest` between −30 and 30,
  `is_recid != -1`, `c_charge_degree != "O"`, `score_text != "N/A"` → 6,172 rows;
  then African-American and Caucasian only → 5278 rows.
- **Target:** `two_year_recid`. **Sensitive attribute:** `race`.
- **Split:** stratified (race × target) 70/30, seed 42 → train 3694, test 1584.

| Split | Group | n | Recidivists | Base rate |
|---|---|---|---|---|
| full | African-American | 3175 | 1661 | 0.523 |
| full | Caucasian | 2103 | 822 | 0.391 |
| full | All | 5278 | 2483 | 0.470 |
| train | African-American | 2222 | 1162 | 0.523 |
| train | Caucasian | 1472 | 575 | 0.391 |
| train | All | 3694 | 1737 | 0.470 |
| test | African-American | 953 | 499 | 0.524 |
| test | Caucasian | 631 | 247 | 0.391 |
| test | All | 1584 | 746 | 0.471 |

## 5. Metrics per group (test split, 95% bootstrap CI)

| Model | Group | n | Selection rate | TPR | FPR | FNR | PPV |
|---|---|---|---|---|---|---|---|
| Vendor (decile ≥ 5) | African-American | 953 | 0.560 [0.529, 0.592] | 0.687 [0.645, 0.730] | 0.421 [0.379, 0.465] | 0.313 [0.270, 0.355] | 0.642 [0.598, 0.681] |
| Vendor (decile ≥ 5) | Caucasian | 631 | 0.347 [0.311, 0.384] | 0.547 [0.480, 0.606] | 0.219 [0.181, 0.260] | 0.453 [0.394, 0.520] | 0.616 [0.549, 0.676] |
| Own LR (p ≥ 0.5) | African-American | 953 | 0.528 [0.496, 0.561] | 0.685 [0.644, 0.728] | 0.355 [0.309, 0.396] | 0.315 [0.272, 0.356] | 0.680 [0.636, 0.720] |
| Own LR (p ≥ 0.5) | Caucasian | 631 | 0.281 [0.246, 0.317] | 0.474 [0.414, 0.535] | 0.156 [0.120, 0.196] | 0.526 [0.465, 0.586] | 0.661 [0.592, 0.725] |
| Own LR + ThresholdOptimizer | African-American | 953 | 0.491 [0.461, 0.523] | 0.621 [0.577, 0.664] | 0.348 [0.303, 0.390] | 0.379 [0.336, 0.423] | 0.662 [0.618, 0.709] |
| Own LR + ThresholdOptimizer | Caucasian | 631 | 0.463 [0.422, 0.502] | 0.632 [0.570, 0.689] | 0.354 [0.303, 0.403] | 0.368 [0.311, 0.430] | 0.534 [0.477, 0.589] |

**Between-group differences and overall performance:**

| Model | Equalized-odds diff. | FPR gap | TPR gap | PPV gap | Selection-rate gap | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Vendor (decile ≥ 5) | 0.202 | 0.202 | 0.141 | 0.026 | 0.213 | 0.657 | 0.656 |
| Own LR (p ≥ 0.5) | 0.212 | 0.198 | 0.212 | 0.019 | 0.247 | 0.679 | 0.676 |
| Own LR + ThresholdOptimizer | 0.010 | 0.006 | 0.010 | 0.128 | 0.028 | 0.638 | 0.637 |

## 6. Fairness

### 6.1 Fairness definition chosen, and why
**Chosen definition: equalized odds** (equal TPR and FPR across groups),
enforced as a promotion gate: equalized-odds difference ≤ 0.10 on the test split.

**Why:** a false positive means labelling as high risk someone who would *not* have
re-offended. In a pre-trial setting this can mean detention of a person who is
legally presumed innocent. We judge that the chance of suffering this error should
not depend on race. The price is that the label is no longer calibrated by group
(section 6.4).

**This is a value judgement, not a technical result.** Calibration (a given label
means the same risk for everyone) is an equally defensible choice. In a real
deployment this choice must be made with legal experts, judges, defence lawyers and
representatives of the people affected, and written down here.

### 6.2 Per-group results before mitigation
- **Vendor score (decile ≥ 5):** FPR 0.421 (African-American) vs
  0.219 (Caucasian); equalized-odds difference 0.202. ProPublica's claim is reproduced.
- **Own LR (p ≥ 0.5):** FPR 0.355 vs 0.156; equalized-odds difference 0.212.
- **Calibration:** both scores are approximately calibrated per group
  (weighted gap between groups' observed rates: vendor 0.075, LR 0.068;
  LR ECE: 0.051 African-American, 0.073 Caucasian).
  Among people labelled high risk, the observed recidivism rate is
  0.680 vs 0.661 (LR). Northpointe's claim is reproduced.
- **Why both cannot hold:** the base rates differ (0.524 vs 0.391).
  For each group, FPR = p/(1−p) · (1−PPV)/PPV · (1−FNR): with equal PPV and
  different p, the FPRs must differ (Chouldechova, 2017; Kleinberg et al., 2016).

Figures: `reports/figures/calibration_vendor.png`, `reports/figures/calibration_logreg.png`.

### 6.3 Mitigation applied
Fairlearn **ThresholdOptimizer** (post-processing, no retraining), fitted on the
train split with `constraints="equalized_odds"`. Learned decision rule per group:

- **African-American:** use the LR score with probability 0.76: high risk if p > 0.501 (28% of the time) or p > 0.484 (72% of the time); with probability 0.24, ignore the score and label high risk at random with probability 0.349.
- **Caucasian:** use the LR score with probability 1.00: high risk if p > 0.420 (100% of the time) or p > 0.409 (0% of the time).

### 6.4 Cost of the mitigation
| | Before (LR, p ≥ 0.5) | After (ThresholdOptimizer) |
|---|---|---|
| Equalized-odds difference | 0.212 | **0.010** |
| PPV gap (calibration of the label) | 0.019 | **0.128** |
| Share labelled high risk, African-American | 0.528 | 0.491 |
| Share labelled high risk, Caucasian | 0.281 | 0.463 |
| FPR, Caucasian | 0.156 | 0.354 |
| Accuracy | 0.679 | 0.638 |
| Balanced accuracy | 0.676 | 0.637 |

- **Calibration is lost:** "high risk" now means a 0.662 recidivism rate for
  African-American defendants but 0.534 for Caucasian defendants.
- **Equality is reached mostly by raising the Caucasian FPR**, not by lowering the
  African-American FPR.
- **Randomized decisions:** for 24% of African-American defendants the
  rule ignores the individual score and labels at random.
- **Accuracy drops** by about 4.2 points.

Figures: `reports/figures/mitigation_rates_before_after.png`, `reports/figures/label_calibration.png`.

### 6.5 Observed recidivism rate per label (calibration of the decision)

| Model | Label | African-American | Caucasian |
|---|---|---|---|
| Vendor (decile ≥ 5) | high risk | 0.642 (n=534) | 0.616 (n=219) |
| Vendor (decile ≥ 5) | low risk | 0.372 (n=419) | 0.272 (n=412) |
| Own LR (p ≥ 0.5) | high risk | 0.680 (n=503) | 0.661 (n=177) |
| Own LR (p ≥ 0.5) | low risk | 0.349 (n=450) | 0.286 (n=454) |
| Own LR + ThresholdOptimizer | high risk | 0.662 (n=468) | 0.534 (n=292) |
| Own LR + ThresholdOptimizer | low risk | 0.390 (n=485) | 0.268 (n=339) |

## 7. Known limitations
- Small test set (1584 people): per-group rates have wide confidence intervals,
  especially in extreme score bins.
- The outcome `two_year_recid` is a new **arrest/charge**, not proven re-offending;
  it reflects policing patterns and may itself be biased.
- Only two racial groups, as recorded in the source data; other groups and
  intersections (e.g. race × sex) are not evaluated.
- Data from one county in 2013–2014; no claim of validity elsewhere.
- The post-processing step **uses race at prediction time**, which raises legal
  questions (disparate treatment) in many jurisdictions.

## 8. Ethical considerations
- Errors have very unequal costs: a false positive can mean detention of a person
  presumed innocent; a false negative can mean release of a person who re-offends.
- No metric removes the need for a human decision-maker; a risk label should be one
  input among many, with the right to contest it.
- The choice between fairness definitions belongs to the people accountable for the
  decision and to those affected by it, not to the model developer alone.

## 9. References
- Angwin, Larson, Mattu & Kirchner (2016). *Machine Bias*. ProPublica.
- Chouldechova (2017). Fair prediction with disparate impact. *Big Data*.
- Kleinberg, Mullainathan & Raghavan (2016). Inherent trade-offs in the fair determination of risk scores.
- Mitchell et al. (2019). Model Cards for Model Reporting. *FAT\**.
- Fairlearn: https://fairlearn.org