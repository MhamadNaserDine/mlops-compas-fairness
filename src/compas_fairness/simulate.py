"""Traffic simulator (Course 8): replay defendants through the API, in phases, with delayed outcomes.

COMPAS has no live traffic, so this script plays the court system: it sends defendants
to /api/predict-batch and, a few batches later, their true outcomes to /api/feedback-batch.
Each phase creates one kind of drift from Course 8:

  normal     same population as the test split
  covariate  P(X) moves:   many more young defendants; the input -> outcome rule is unchanged
  prior      P(Y) moves:   re-offenders are 3x more frequent; each type of person is unchanged
  concept    P(Y|X) moves: same inputs as usual, but re-offence halves for one group

Run the API first (uv run compas-dashboard), then in another terminal:
  uv run compas-simulate
  uv run compas-simulate --phases normal,concept --per-phase 400 --interval 0.5
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from collections import deque

import numpy as np
import pandas as pd

from compas_fairness import config as cfg

AA = cfg.GROUPS[0]
INPUTS = ["age", "priors_count", "c_charge_degree", cfg.SENSITIVE]
PHASES = {
    "normal": "Same population as the test split, real outcomes.",
    "covariate": "Covariate drift, P(X): many more defendants under 30. The input-outcome rule is unchanged.",
    "prior": "Prior shift, P(Y): re-offenders are 3x more frequent in the traffic.",
    "concept": f"Concept drift, P(Y|X): usual inputs, but re-offence halves for {AA} defendants.",
}


def sample_phase(pool: pd.DataFrame, phase: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n defendants (inputs + true outcome) for one phase, drawn from the test split."""
    if phase == "covariate":
        weights = np.where(pool["age"] < 30, 6.0, 1.0)
    elif phase == "prior":
        weights = np.where(pool[cfg.TARGET] == 1, 3.0, 1.0)
    elif phase in ("normal", "concept"):
        weights = np.ones(len(pool))
    else:
        raise ValueError(f"unknown phase {phase!r}; choose from {', '.join(PHASES)}")
    idx = rng.choice(len(pool), size=n, p=weights / weights.sum())
    batch = pool.iloc[idx][INPUTS + [cfg.TARGET]].reset_index(drop=True)
    if phase == "concept":                                   # same X, different Y for one group
        flip = (batch[cfg.SENSITIVE] == AA) & (batch[cfg.TARGET] == 1) & (rng.random(n) < 0.5)
        batch.loc[flip, cfg.TARGET] = 0
    return batch


class Api:
    """Minimal JSON client (standard library only, so it also runs inside Docker)."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _call(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.load(resp)

    def get(self, path: str) -> dict:
        return self._call(path)

    def post(self, path: str, payload: dict) -> dict:
        return self._call(path, payload)


def _status(api: Api, phase: str, sent: int, labels: int) -> str:
    drift = api.get("/api/drift").get("signals", {})
    perf = api.get("/api/performance")["models"]["champion"]
    shown = [f"{k} {drift[k]['psi']:.2f}" for k in ("age", "score", "decision") if k in drift]
    psi = "  ".join(shown) or "window filling"
    eod = perf["equalized_odds_difference"]
    gate = "" if eod is None else ("  PASS" if perf["passes_gate"] else "  FAIL")
    eod_txt = "waiting for labels" if eod is None else f"{eod:.3f}{gate}"
    return f"[{phase:9}] sent {sent:5}  labels {labels:5} | PSI {psi} | live EOD (champion) {eod_txt}"


def run(api, pool: pd.DataFrame, phases: list[str], per_phase: int = 1000, batch: int = 25,
        label_delay: int = 10, label_rate: float = 1.0, interval: float = 1.0, seed: int = cfg.SEED,
        report_every: int = 4, log=print) -> dict:
    """Send every phase; outcomes of batch k are sent after batch k + label_delay."""
    rng = np.random.default_rng(seed)
    queue: deque = deque()                       # (batch index when due, feedback items)
    sent = labels = step = 0

    def deliver(force: bool = False) -> None:
        nonlocal labels
        while queue and (force or queue[0][0] < step):         # after batch k + label_delay
            _, items = queue.popleft()
            if items:
                labels += api.post("/api/feedback-batch", {"items": items})["joined"]

    for phase in phases:
        log(f"\n=== {phase}: {PHASES[phase]}")
        data = sample_phase(pool, phase, per_phase, rng)
        for start in range(0, len(data), batch):
            chunk = data.iloc[start:start + batch]
            rows = json.loads(chunk[INPUTS].to_json(orient="records"))
            results = api.post("/api/predict-batch", {"rows": rows})["results"]
            arrives = rng.random(len(chunk)) < label_rate        # some outcomes never come back
            items = [{"request_id": r["request_id"], "two_year_recid": int(y)}
                     for r, y, a in zip(results, chunk[cfg.TARGET], arrives) if a]
            queue.append((step + label_delay, items))
            sent += len(chunk)
            step += 1
            deliver()
            if step % report_every == 0:
                log(_status(api, phase, sent, labels))
            if interval:
                time.sleep(interval)
    deliver(force=True)                                       # the last outcomes arrive
    log("\n=== done: all outcomes delivered")
    log(_status(api, phases[-1], sent, labels))
    return {"sent": sent, "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate production traffic with drift and delayed outcomes.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API address")
    parser.add_argument("--phases", default="normal,covariate,prior,concept",
                        help=f"comma-separated, from: {', '.join(PHASES)}")
    parser.add_argument("--per-phase", type=int, default=1000, help="defendants per phase")
    parser.add_argument("--batch", type=int, default=25, help="defendants per request")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--label-delay", type=int, default=10, help="outcomes arrive this many batches later")
    parser.add_argument("--label-rate", type=float, default=1.0, help="share of outcomes that ever arrive")
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    args = parser.parse_args()

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    unknown = [p for p in phases if p not in PHASES]
    if unknown:
        parser.error(f"unknown phase(s) {unknown}; choose from {', '.join(PHASES)}")
    api = Api(args.url)
    try:
        api.get("/api/health")
    except (urllib.error.URLError, ConnectionError):
        parser.exit(1, f"The API is not reachable at {args.url}. Start it first: uv run compas-dashboard\n")
    run(api, pd.read_csv(cfg.TEST_CSV), phases, args.per_phase, args.batch, args.label_delay,
        args.label_rate, args.interval, args.seed)


if __name__ == "__main__":
    main()
