# Model Card: compas-risk v$version (logistic regression + ThresholdOptimizer)

Format: Mitchell et al. (2019), *Model Cards for Model Reporting*.
All numbers are computed on the **test split** (n = $n_test) and generated automatically
by `src/compas_fairness/model_card.py`.

## 1. Model details
- **Owners:** Mhamad Naser Dine, Marwa Zeineddine and Ali Srour, USJ – ESIB, MLOps course (Fall 2026), Project F1
- **Registered model:** `compas-risk`, **version $version**, alias **@champion** (MLflow run `$run_id`)
- **Model:** logistic regression on `age`, `priors_count`, `c_charge_degree`
  (race is **not** a feature), followed by Fairlearn **ThresholdOptimizer**
  (constraint: equalized odds, objective: balanced accuracy, `prefit=True`).
- **Inputs at prediction time:** `age`, `priors_count`, `c_charge_degree`, **`race`**
  (race is needed to choose the group-specific decision rule).
- **Output:** LR probability of two-year recidivism and a binary label (1 = high risk).
- **Code:** https://github.com/MhamadNaserDine/mlops-compas-fairness
- **Card generated:** $date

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
  SHA-256: `$sha`
- **Filters (ProPublica's standard):** `days_b_screening_arrest` between −30 and 30,
  `is_recid != -1`, `c_charge_degree != "O"`, `score_text != "N/A"` → 6,172 rows;
  then African-American and Caucasian only → $n_total rows.
- **Target:** `two_year_recid`. **Sensitive attribute:** `race`.
- **Split:** stratified (race × target) 70/30, seed 42 → train $n_train, test $n_test.

$data_table

## 5. Metrics per group (test split, 95% bootstrap CI)

$metrics_table

**Between-group differences and overall performance:**

$diff_table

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
- **Vendor score (decile ≥ 5):** FPR $vendor_fpr_aa (African-American) vs
  $vendor_fpr_c (Caucasian); equalized-odds difference $vendor_eod. ProPublica's claim is reproduced.
- **Own LR (p ≥ 0.5):** FPR $lr_fpr_aa vs $lr_fpr_c; equalized-odds difference $eod_before.
- **Calibration:** both scores are approximately calibrated per group
  (weighted gap between groups' observed rates: vendor $vendor_gap, LR $lr_gap;
  LR ECE: $ece_aa African-American, $ece_c Caucasian).
  Among people labelled high risk, the observed recidivism rate is
  $lr_ppv_aa vs $lr_ppv_c (LR). Northpointe's claim is reproduced.
- **Why both cannot hold:** the base rates differ ($base_aa vs $base_c).
  For each group, FPR = p/(1−p) · (1−PPV)/PPV · (1−FNR): with equal PPV and
  different p, the FPRs must differ (Chouldechova, 2017; Kleinberg et al., 2016).

Figures: `reports/figures/calibration_vendor.png`, `reports/figures/calibration_logreg.png`.

### 6.3 Mitigation applied
Fairlearn **ThresholdOptimizer** (post-processing, no retraining), fitted on the
train split with `constraints="equalized_odds"`. Learned decision rule per group:

$thresholds

### 6.4 Cost of the mitigation
| | Before (LR, p ≥ 0.5) | After (ThresholdOptimizer) |
|---|---|---|
| Equalized-odds difference | $eod_before | **$eod_after** |
| PPV gap (calibration of the label) | $ppv_diff_before | **$ppv_diff_after** |
| Share labelled high risk, African-American | $sel_aa_before | $sel_aa_after |
| Share labelled high risk, Caucasian | $sel_c_before | $sel_c_after |
| FPR, Caucasian | $fpr_c_before | $fpr_c_after |
| Accuracy | $acc_before | $acc_after |
| Balanced accuracy | $bacc_before | $bacc_after |

- **Calibration is lost:** "high risk" now means a $to_ppv_aa recidivism rate for
  African-American defendants but $to_ppv_c for Caucasian defendants.
- **Equality is reached mostly by raising the Caucasian FPR**, not by lowering the
  African-American FPR.
- **Randomized decisions:** for $p_ignore_aa of African-American defendants the
  rule ignores the individual score and labels at random.
- **Accuracy drops** by about $acc_drop points.

Figures: `reports/figures/mitigation_rates_before_after.png`, `reports/figures/label_calibration.png`.

### 6.5 Observed recidivism rate per label (calibration of the decision)

$label_cal_table

## 7. Known limitations
- Small test set ($n_test people): per-group rates have wide confidence intervals,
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