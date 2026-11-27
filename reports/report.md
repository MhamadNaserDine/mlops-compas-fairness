# The impossibility result in practice: COMPAS

**Project F1, MLOps course (Fall 2026), USJ – ESIB**
Mhamad Naser Dine, Marwa Zeineddine and Ali Srour · Repo: https://github.com/MhamadNaserDine/mlops-compas-fairness

**Data:** ProPublica, *Machine Bias* (2016), `compas-scores-two-years.csv`,
https://github.com/propublica/compas-analysis (no licence file; cited as source).
All numbers are on the **test split** (n = 1,584: 953 African-American, 631 Caucasian)
unless stated otherwise. Brackets are 95% bootstrap confidence intervals.

---

## Evidence map

| Question | Answer in one line | Figure | Key numbers |
|---|---|---|---|
| **Q1a** FPR gap | Reproduced: Black non-reoffenders flagged ~2× as often | `mitigation_rates_before_after.png` (left bars), §1.2 table | Vendor FPR 0.421 vs 0.219; LR 0.355 vs 0.156; EOD 0.202 / 0.212 |
| **Q1b** Calibration | Reproduced (approximately): same score ≈ same risk | `calibration_vendor.png`, `calibration_logreg.png` | Vendor PPV 0.642 vs 0.616; LR ECE 0.051 / 0.073 |
| **Q1c** Why both can't hold | Base rates differ: 0.524 vs 0.391 | §1.4 identity table | Formula gives FPR 0.422 / 0.219 = measured |
| **Q2a** Calibration after mitigation | Broken: "high risk" means 66% vs 53% | `label_calibration.png` | PPV gap 0.019 → 0.128 |
| **Q2b** Share labelled high risk | AA ↓ 0.528 → 0.491, Caucasian ↑ 0.281 → 0.463 | `mitigation_rates_before_after.png` (left panel) | EOD 0.212 → 0.010; accuracy 0.679 → 0.638 |
| **Q3** Which property, who decides | Equalized odds as goal, but a value judgement for stakeholders | `/what-if` demo result, model card §6 | Same person (p = 0.459): low risk if Black, high risk if white |

---

## 0. Setup in brief

- **Data:** 7,214 defendants → ProPublica's standard filters → 6,172 → African-American
  and Caucasian only → 5,278. Stratified (race × outcome) 70/30 split, seed 42.
- **Base rates p = P(two_year_recid = 1 | race):** African-American **0.524**, Caucasian **0.391** (test).
- **Two scores audited:**
  1. Vendor `decile_score`, high risk = decile ≥ 5.
  2. Own logistic regression on `age`, `priors_count`, `c_charge_degree` (race not a feature),
     high risk = p ≥ 0.5. Test AUC 0.722, accuracy 0.679.
- **Tools:** Fairlearn `MetricFrame` (selection rate, TPR, FPR, FNR, PPV per group),
  `equalized_odds_difference`, `ThresholdOptimizer`; MLflow tracking and registry.

---

## Q1. Reproduce both claims. Why can't both properties hold here?

### 1.1 ProPublica's claim: unequal error rates

| Score | Group | n | FPR | FNR | Selection rate |
|---|---|---|---|---|---|
| Vendor (decile ≥ 5) | African-American | 953 | **0.421** [0.379, 0.465] | 0.313 | 0.560 |
| | Caucasian | 631 | **0.219** [0.181, 0.260] | 0.453 | 0.347 |
| Own LR (p ≥ 0.5) | African-American | 953 | **0.355** [0.309, 0.396] | 0.315 | 0.528 |
| | Caucasian | 631 | **0.156** [0.120, 0.196] | 0.526 | 0.281 |

Among defendants who did **not** re-offend, African-American defendants were labelled
high risk about **twice** as often as Caucasian defendants, with non-overlapping
confidence intervals. The error goes the other way for false negatives: Caucasian
re-offenders were more often labelled low risk. Equalized-odds difference:
**0.202** (vendor), **0.212** (own LR), both far above the 0.10 gate.
Our own model reproduces the gap **without using race**, so the gap is not
specific to the vendor's formula.

### 1.2 Northpointe's claim: calibration in both groups

![Vendor calibration](figures/calibration_vendor.png)

![LR calibration](figures/calibration_logreg.png)

- **Vendor:** the observed recidivism rate rises with the decile in both groups and
  the two curves are close (weighted gap between groups: **0.075**).   Some middle deciles differ: at deciles 3–4, African-American defendants re-offend
  *more* often than Caucasian defendants with the same score (0.469 vs 0.289 and
  0.515 vs 0.343; intervals barely overlap), so there the score slightly
  *under*-estimates African-American risk. These bins are small (70–101 people
  per group) and the intervals are wide.
- **Calibration of the label:** among people labelled high risk, **64.2%** of
  African-American and **61.6%** of Caucasian defendants re-offended (overlapping CIs).
- **Own LR:** close to the diagonal in both groups (ECE **0.051** and **0.073**).

So both scores are **approximately calibrated by group**: a given score means about
the same risk regardless of race. On our 1,584-person test set this holds
approximately, with wider uncertainty than ProPublica's full-data analysis.

### 1.3 The bottom panels show why the FPR gap appears
African-American defendants are concentrated in high deciles (176 in deciles 9–10 vs 36
Caucasian) and Caucasian defendants in low deciles (172 vs 107 in decile 1). With **one**
cut-off, more African-American defendants cross it, including non-reoffenders.

### 1.4 Why both cannot hold: the base rates
For each group (Chouldechova, 2017):

FPR = p / (1 − p) · (1 − PPV) / PPV · (1 − FNR)

| Vendor score | p | (1 − PPV)/PPV | 1 − FNR | FPR from formula | FPR measured |
|---|---|---|---|---|---|
| African-American | 0.524 | 0.358 / 0.642 | 0.687 | **0.422** | 0.421 |
| Caucasian | 0.391 | 0.384 / 0.616 | 0.547 | **0.219** | 0.219 |

PPV is almost equal in both groups (calibration), but **p differs (0.524 vs 0.391)**.
Through the identity, a different p forces a different FPR (or FNR). Calibration and
equal error rates can only hold together if the base rates are equal or the classifier
is perfect (Kleinberg et al., 2016). **ProPublica and Northpointe were both right**:
they measured two different properties, and this data cannot satisfy both.

---

## Q2. After ThresholdOptimizer, what happened to calibration and to the share labelled high risk?

**Mitigation:** Fairlearn `ThresholdOptimizer` on our LR (`prefit=True`,
`constraints="equalized_odds"`, `objective="balanced_accuracy_score"`), fitted on the
train split. Learned rules:
- **Caucasian:** high risk if p > **0.42** (cut-off lowered from 0.5).
- **African-American:** cut-off ≈ **0.48–0.50**, but in **24%** of cases the score is
  ignored and the label is drawn at random (probability 0.349 of "high risk").

![Before vs after](figures/mitigation_rates_before_after.png)

### 2.1 Error rates are equalized
| | Before | After |
|---|---|---|
| FPR, AA vs Caucasian | 0.355 vs 0.156 | **0.348 vs 0.354** |
| TPR, AA vs Caucasian | 0.685 vs 0.474 | **0.621 vs 0.632** |
| Equalized-odds difference | 0.212 | **0.010** (passes the 0.10 gate) |

Equality was reached mainly by **raising the Caucasian FPR** (0.156 → 0.354), not by
lowering the African-American FPR (0.355 → 0.348).

### 2.2 Calibration is broken

![Label calibration](figures/label_calibration.png)

| Observed recidivism rate | Labelled high risk: AA | Labelled high risk: Caucasian | Gap |
|---|---|---|---|
| Vendor | 0.642 | 0.616 | 0.026 |
| Own LR, before | 0.680 | 0.661 | 0.019 |
| **Own LR, after** | **0.662** | **0.534** | **0.128** |

After mitigation, "high risk" means a **66%** recidivism rate for African-American
defendants but **53%** for Caucasian defendants: the label no longer means the same
thing across groups. The same holds for "low risk" (0.390 vs 0.268). The identity