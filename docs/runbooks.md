# Runbooks: what to do when an alert fires

Every Prometheus alert in [`monitoring/prometheus/alerts.yml`](../monitoring/prometheus/alerts.yml)
links to one section here. Each section answers three questions: **what does it mean, what do I
check, what do I do?**

**Severity:** `critical` = act now · `warning` = investigate today · `info` = keep an eye on it.

**The four possible decisions (Course 8, "closing the loop"):**

| Decision | When |
|---|---|
| **Fix** | the problem is in the pipeline or the service (bad input, bug, crash), not in the model |
| **Accept** | the change is real but harmless: document it, and maybe update the drift reference |
| **Retrain** | the population or the input-outcome relationship really changed, and labels show the model got worse |
| **Roll back** | the current champion is worse than the previous version: move the `@champion` alias back |

**Where to look:**
- Grafana: <http://localhost:3000>
- Prometheus alerts: <http://localhost:9090/alerts>
- API: `/api/drift`, `/api/performance`, `/api/registry`, `/metrics`

**Rolling back = moving the alias (no rebuild, no redeploy).** All versions stay in the MLflow
registry; only `@champion` moves, and the running API reloads it:

```bash
uv run compas-model status                                    # versions, aliases, EOD, gate, history
uv run compas-model rollback --reason "FairnessGateBreached" --reload http://localhost:8000
uv run compas-model promote 4 --reason "retrained, gate passed" --reload http://localhost:8000

# Docker: the registry is inside the container
docker compose exec api compas-model rollback --reason "..." --reload http://localhost:8000
```

The command **refuses** a version that fails the fairness gate (EOD > 0.10 on the test split) or is not a
ThresholdOptimizer model, never moves `@challenger` (the shadow model), and records who, when and why on the
model version (`promoted_at`, `promoted_by`, `promotion_reason`) and in the `champion_history` tag.
If no other version passes the gate, there is nothing safe to roll back to: **retrain** instead.

---

## ApiDown

**Means:** Prometheus cannot reach `/metrics` for 1 minute. Nobody can be scored.

**Check:**
1. `docker compose ps`: is `api` running and `(healthy)`?
2. `docker compose logs api --tail 50`: a crash at start-up usually means the registry or the model files are missing.
3. Prometheus targets page: <http://localhost:9090/targets>.

**Do:** **Fix.** Restart with `docker compose up -d api`. If start-up fails on the model, rebuild
the image (`docker compose up -d --build`), which re-runs the pipeline and the registry.

## HighErrorRate

**Means:** more than 5% of requests fail with a 5xx server error for 2 minutes.

**Check:**
1. Grafana → *Requests by status code* and *Requests / s by endpoint*: which endpoint fails?
2. `docker compose logs api --tail 100`: look for the Python traceback.
3. Did the input format change (new charge code, missing field)? 422 errors are the client's fault; 5xx are ours.

**Do:** **Fix** the bug. If it started right after a new model version was promoted, **roll back** the alias.

## HighLatencyP95

**Means:** 5% of requests take more than 1 second, for 5 minutes.

**Check:**
1. Grafana → *p95 latency by endpoint*: is it `/api/predict-batch` (large batches) or every endpoint?
2. *Requests / s*: is the traffic much higher than usual?
3. `docker stats`: is the container out of CPU or memory?

**Do:** **Fix.** Smaller batches, more API workers, or more resources. The model itself is a logistic
regression and should take milliseconds.

## InputDriftAct

**Means:** an input (`age`, `priors_count`, `charge`, or the `group_mix`) has PSI > 0.25 for 1 minute:
the people being scored now are clearly different from the people in the test split.

**Check:**
1. Grafana → *PSI by signal* and *Mean age / prior offences by group*: which input moved, and in which direction?
2. Is it a **data problem** (a unit changed, a default value like age = 0, a broken join)? Look at raw requests.
3. Or is it a **real change** in the population (a new policy, a new court, an age-specific programme)?
4. Drift is not degradation: check *Live accuracy* and *Live equalized-odds difference* as soon as labels arrive.

**Do:**
- data problem → **Fix** the upstream pipeline;
- real change, but accuracy and EOD stay within the gate → **Accept**: document it, and consider refreshing the drift reference;
- real change and EOD or accuracy get worse → **Retrain** on recent labelled data, re-run the ThresholdOptimizer, and promote only if the gate passes.

In our simulation (more defendants under 30), age PSI reached about 0.7 and the champion's live EOD went above 0.10:
equalized odds learned on one population does not automatically hold on another.

## InputDriftWatch

**Means:** an input has PSI between 0.10 and 0.25 for 2 minutes: a moderate shift.

**Check:** the same panels as InputDriftAct. Is the PSI still rising? Is the window big enough? With fewer than a few hundred defendants, PSI is noisy.

**Do:** usually nothing yet (**Accept / watch**). Escalate to InputDriftAct actions if it keeps rising.

## OutputDrift

**Means:** the model's **outputs** moved: the score distribution or the share of high-risk decisions has PSI > 0.25.

**Check:**
1. Did the inputs move too (InputDriftAct firing)? Then outputs moving is expected.
2. If the inputs did **not** move, the model or its thresholds changed: check `/api/registry` and *Loaded versions*. Was a new version promoted?
3. Grafana → *High-risk share by group*: did it change for one group only?

**Do:** unexpected version change → **Roll back**. It follows input drift → handle it as InputDriftAct.

## ShadowDisagreement

**Means:** the champion (ThresholdOptimizer) and the challenger (plain logistic regression) give different decisions
for more than 30% of defendants (about 15% on the test split).

**Check:** this is a shadow comparison (Course 4). It is expected to rise when the population shifts, because
the champion uses group-specific thresholds and randomization. See which group: *High-risk share by group*.

**Do:** **Accept** if it follows a known drift. If it happens with no drift, check that the right versions are loaded.

## FairnessGateBreached

**Means:** on the last labelled predictions (at least 300 in total and 30 per group), the champion's
**equalized-odds difference is above 0.10** (it was 0.010 on the test split). The model now treats the two
groups differently: one group's error rates (TPR or FPR) are higher. This is the most important alert of the project.

**Check:**
1. Grafana → *Live false positive rate by group* and *Live true positive rate by group*: which rate split, for which group?
2. *Live base rate by group*: did the re-offence rate of one group change? That is **concept drift** (P(Y|X) changed). PSI on the inputs can be completely flat in this case.
3. *PSI by signal*: did the population change (covariate drift)?
4. Small groups give wide confidence intervals. Check `/api/performance` for the per-group `n` and the 95% CI before acting.
5. Remember the impossibility result: if base rates changed, calibration and equalized odds cannot both hold; decide which one matters.

**Do:**
- the previous champion passes the gate on the **same live labels** → **Roll back**: `compas-model rollback --reason "FairnessGateBreached" --reload <API URL>`;
- no version passes → **Retrain**: refit the logistic regression and the ThresholdOptimizer on recent labelled data, run the pipeline, and promote only if the CI fairness gate passes;
- until fixed, flag the decisions for human review. COMPAS scores feed decisions about people.

## FprGapBetweenGroups

**Means:** the live false positive rate (non-re-offenders labelled high risk) differs by more than 10 points
between African-American and Caucasian defendants. This is the exact harm ProPublica reported.

**Check:** the FPR panel and the confidence intervals in `/api/performance`. Usually fires together with FairnessGateBreached.

**Do:** the same as FairnessGateBreached.

## AccuracyDrop

**Means:** live accuracy of the champion is below 60% (63.8% on the test split).

**Check:**
1. Did the base rates change (*Live base rate by group*)? A prior shift changes accuracy even if the model is unchanged.
2. Is it one group or both?
3. Compare with the challenger's live accuracy.

**Do:** **Retrain** if the drop lasts and the labels are reliable; **roll back** if a recent promotion caused it.

## LabelsStopped

**Means:** defendants are being scored, but no true outcomes have arrived for 10 minutes.
Without labels, accuracy and fairness cannot be checked (Course 8: label delay). Drift metrics still work.

**Check:** is the feedback job (`/api/feedback-batch`) still running? Do `request_id`s still match?

**Do:** **Fix** the feedback pipeline. Meanwhile, rely on the drift alerts as early warning.
For real COMPAS data the label delay is **two years**, so this monitoring would use proxies and periodic audits.
