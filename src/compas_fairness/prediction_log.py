"""Prediction log and delayed labels (Course 8, "the label-delay problem").

1. Every prediction served in production is written as one JSON line with a request_id.
2. The true outcome arrives later (for COMPAS: two years later) through POST /feedback.
3. Prediction and outcome are joined on request_id, and live per-group performance and
   fairness (TPR, FPR, PPV, equalized-odds difference) are computed on a window of
   labelled predictions (Course 10: "Production: per-group performance on dashboards").

request_id lives in the log files only, never in a Prometheus label (cardinality trap).
Groups with fewer than MIN_LABELS_PER_GROUP labelled defendants are not reported
(Course 10: small groups, wide intervals); every rate comes with a 95% interval.
"""
import json
import math
import threading
import uuid
from collections import OrderedDict, deque
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from prometheus_client import Counter, Gauge

from compas_fairness import config as cfg

LABEL_WINDOW = 1000            # most recent labelled predictions used for live metrics
MIN_LABELS_PER_GROUP = 30
MAX_PENDING = 200_000          # predictions still waiting for their outcome
ALIASES = ("champion", "challenger")

LABELS_RECEIVED = Counter("labels_received_total", "True outcomes received (delayed labels)", ["group"])
LABELLED_WINDOW = Gauge("labelled_window_size", "Labelled predictions in the live performance window")
PERF_RATE = Gauge(
    "perf_rate", "Live per-group rate on labelled predictions", ["alias", "group", "metric"],
)   # metric: base_rate, selection_rate, tpr, fpr, ppv
PERF_ACCURACY = Gauge("perf_accuracy", "Live accuracy on labelled predictions", ["alias"])
FAIRNESS_EOD = Gauge("fairness_eod", "Live equalized-odds difference on labelled predictions", ["alias"])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _rate(num: int, den: int) -> dict | None:
    """Proportion with a 95% normal-approximation interval (None if undefined)."""
    if den == 0:
        return None
    p = num / den
    half = 1.96 * math.sqrt(p * (1 - p) / den)
    return {"value": round(p, 4), "ci95": [round(max(0.0, p - half), 4), round(min(1.0, p + half), 4)], "n": den}


def group_rates(records: list[dict], alias: str) -> dict:
    """Confusion-matrix rates for one model version on one group's labelled records."""
    y = [r["two_year_recid"] for r in records]
    d = [bool(r[f"{alias}_high_risk"]) for r in records]
    tp = sum(1 for yi, di in zip(y, d) if yi == 1 and di)
    fp = sum(1 for yi, di in zip(y, d) if yi == 0 and di)
    fn = sum(1 for yi, di in zip(y, d) if yi == 1 and not di)
    tn = sum(1 for yi, di in zip(y, d) if yi == 0 and not di)
    n = len(records)
    return {
        "n": n,
        "base_rate": _rate(tp + fn, n),
        "selection_rate": _rate(tp + fp, n),
        "tpr": _rate(tp, tp + fn),
        "fpr": _rate(fp, fp + tn),
        "ppv": _rate(tp, tp + fp),
        "accuracy_correct": tp + tn,
    }


class PredictionLog:
    """Append-only JSON-lines logs + the join of predictions with their delayed outcomes."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pred_path = self.dir / "predictions.jsonl"
        self.feedback_path = self.dir / "feedback.jsonl"
        self.pending: OrderedDict[str, dict] = OrderedDict()
        self.labelled: deque = deque(maxlen=LABEL_WINDOW)
        self.n_predictions = 0
        self.n_labels = 0
        self._lock = threading.Lock()
        self._reload()
        self.publish()

    # ---------- writing ----------
    def log_predictions(self, scored: pd.DataFrame, versions: dict) -> list[str]:
        """Write one line per scored defendant; return their request_ids."""
        ts, ids, lines = _now(), [], []
        for r in scored.to_dict("records"):
            rid = uuid.uuid4().hex
            rec = {
                "request_id": rid, "ts": ts,
                "champion_version": str(versions["champion"]), "challenger_version": str(versions["challenger"]),
                "age": int(r["age"]), "priors_count": int(r["priors_count"]),
                "c_charge_degree": r["c_charge_degree"], cfg.SENSITIVE: r[cfg.SENSITIVE],
                "probability": float(r["logreg_probability"]),
                "champion_high_risk": bool(r["champion_high_risk"]),
                "challenger_high_risk": bool(r["challenger_high_risk"]),
            }
            ids.append(rid)
            lines.append(json.dumps(rec))
            with self._lock:
                self._add_pending(rec)
        with self._lock, open(self.pred_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
            self.n_predictions += len(lines)
        return ids

    def add_feedback(self, request_id: str, outcome: int, publish: bool = True) -> bool:
        """Join a true outcome to its prediction. False if unknown or already labelled.

        publish=False when adding a batch: call publish() once at the end.
        """
        with self._lock:
            rec = self.pending.pop(request_id, None)
            if rec is None:
                return False
            with open(self.feedback_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"request_id": request_id, "ts": _now(), cfg.TARGET: int(outcome)}) + "\n")
            self._label(rec, int(outcome))
            LABELS_RECEIVED.labels(rec[cfg.SENSITIVE]).inc()
        if publish:
            self.publish()
        return True

    # ---------- reading ----------
    def performance(self) -> dict:
        """Live per-group performance and fairness on the labelled window."""
        with self._lock:
            window = list(self.labelled)
            n_pred, n_lab = self.n_predictions, self.n_labels
        by_group = {g: [r for r in window if r[cfg.SENSITIVE] == g] for g in cfg.GROUPS}
        models = {}
        for alias in ALIASES:
            groups, enough = {}, True
            for g, recs in by_group.items():
                if len(recs) < MIN_LABELS_PER_GROUP:
                    groups[g] = {"n": len(recs), "status": f"waiting for {MIN_LABELS_PER_GROUP} labels"}
                    enough = False
                else:
                    groups[g] = group_rates(recs, alias)
            correct = sum(groups[g].get("accuracy_correct", 0) for g in cfg.GROUPS)
            eod = None
            if enough:
                a, b = (groups[g] for g in cfg.GROUPS)
                gaps = [abs(a[m]["value"] - b[m]["value"]) for m in ("tpr", "fpr") if a[m] and b[m]]
                eod = round(max(gaps), 4) if gaps else None
            models[alias] = {
                "version": window[-1][f"{alias}_version"] if window else None,
                "accuracy": round(correct / len(window), 4) if enough and window else None,
                "equalized_odds_difference": eod,
                "passes_gate": None if eod is None else eod <= cfg.EOD_GATE,
                "groups": {g: {k: v for k, v in s.items() if k != "accuracy_correct"} for g, s in groups.items()},
            }
        return {
            "predictions_logged": n_pred,
            "labels_received": n_lab,
            "label_coverage": round(n_lab / n_pred, 4) if n_pred else 0.0,
            "window_size": len(window),
            "window_max": LABEL_WINDOW,
            "min_labels_per_group": MIN_LABELS_PER_GROUP,
            "fairness_gate": f"EOD <= {cfg.EOD_GATE}",
            "models": models,
        }

    # ---------- internals ----------
    def _add_pending(self, rec: dict) -> None:
        self.pending[rec["request_id"]] = rec
        while len(self.pending) > MAX_PENDING:
            self.pending.popitem(last=False)

    def _label(self, rec: dict, outcome: int) -> None:
        self.labelled.append({**rec, cfg.TARGET: outcome})
        self.n_labels += 1

    def _reload(self) -> None:
        """Rebuild the join from the log files after a restart."""
        if self.pred_path.exists():
            for line in self.pred_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._add_pending(json.loads(line))
                    self.n_predictions += 1
        if self.feedback_path.exists():
            for line in self.feedback_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    fb = json.loads(line)
                    rec = self.pending.pop(fb["request_id"], None)
                    if rec is not None:
                        self._label(rec, int(fb[cfg.TARGET]))

    def publish(self) -> None:
        """Push the live numbers to the Prometheus gauges."""
        perf = self.performance()
        LABELLED_WINDOW.set(perf["window_size"])
        for alias, m in perf["models"].items():
            if m["accuracy"] is not None:
                PERF_ACCURACY.labels(alias).set(m["accuracy"])
            if m["equalized_odds_difference"] is not None:
                FAIRNESS_EOD.labels(alias).set(m["equalized_odds_difference"])
            for g, s in m["groups"].items():
                for metric in ("base_rate", "selection_rate", "tpr", "fpr", "ppv"):
                    if s.get(metric):
                        PERF_RATE.labels(alias, g, metric).set(s[metric]["value"])
