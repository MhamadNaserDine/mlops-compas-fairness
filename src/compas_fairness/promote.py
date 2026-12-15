"""Closing the loop (Course 7 + 8): promote or roll back the @champion alias, guarded by the fairness gate.

A rollback is not a rebuild: the model versions stay in the MLflow registry and only the
@champion alias moves. The API then reloads models:/compas-risk@champion (no redeploy).

  uv run compas-model status                       versions, aliases, EOD, gate
  uv run compas-model rollback --reason "..."      @champion -> previous version that passed the gate
  uv run compas-model promote 4 --reason "..."     @champion -> version 4 (refused if it fails the gate)

  add --reload http://localhost:8000 to make the running API load the new champion at once.
  In Docker the registry lives in the container:  docker compose exec api compas-model status

Rules:
- the new champion must pass the fairness gate (EOD <= 0.10 on the test split, tag `fairness_gate`);
- it must be a ThresholdOptimizer version (the API's champion slot uses race-aware thresholds);
- @challenger (plain logistic regression, the shadow model) is never moved by this command;
- every move is recorded: model-version tags (who/when/why) and a `champion_history` tag on the model.
"""
import argparse
import getpass
import json
import sys
import urllib.request
from datetime import UTC, datetime

from compas_fairness.mitigate import MODEL_NAME as TO_NAME
from compas_fairness.tracking import REGISTERED_MODEL, TRACKING_URI

HISTORY_TAG = "champion_history"


class PromotionError(Exception):
    """The requested alias move would break a rule (fairness gate, model type, unknown version)."""


def passes_gate(version) -> bool:
    return (version.tags or {}).get("fairness_gate", "").endswith("pass")


def _run_name(client, version) -> str | None:
    try:
        return client.get_run(version.run_id).info.run_name
    except Exception:
        return None


def versions_table(client, name: str = REGISTERED_MODEL) -> list[dict]:
    """One row per version, newest first: aliases, model type, EOD, gate."""
    model = client.get_registered_model(name)
    aliases: dict[int, list[str]] = {}
    for alias, ver in (model.aliases or {}).items():
        aliases.setdefault(int(ver), []).append(alias)
    rows = []
    for v in client.search_model_versions(f"name='{name}'"):
        tags = v.tags or {}
        eod = tags.get("equalized_odds_difference")
        rows.append({
            "version": int(v.version),
            "aliases": sorted(aliases.get(int(v.version), [])),
            "model": _run_name(client, v),
            "eod": float(eod) if eod is not None else None,
            "gate": "pass" if passes_gate(v) else "fail",
            "promoted": tags.get("promoted_at", ""),
            "reason": tags.get("promotion_reason", ""),
        })
    return sorted(rows, key=lambda r: -r["version"])


def current_champion(client, name: str = REGISTERED_MODEL) -> int | None:
    ver = (client.get_registered_model(name).aliases or {}).get("champion")
    return int(ver) if ver is not None else None


def history(client, name: str = REGISTERED_MODEL) -> list[int]:
    raw = (client.get_registered_model(name).tags or {}).get(HISTORY_TAG, "")
    return [int(x) for x in raw.split(",") if x.strip()]


def check_eligible(client, version: int, name: str = REGISTERED_MODEL) -> None:
    """Raise PromotionError unless `version` may become @champion."""
    found = [v for v in client.search_model_versions(f"name='{name}'") if int(v.version) == version]
    if not found:
        raise PromotionError(f"{name} has no version {version}")
    v = found[0]
    if not passes_gate(v):
        eod = (v.tags or {}).get("equalized_odds_difference", "?")
        raise PromotionError(f"v{version} fails the fairness gate (EOD {eod} > 0.10): it cannot be champion")
    if _run_name(client, v) != TO_NAME:
        raise PromotionError(f"v{version} is not a ThresholdOptimizer model ({_run_name(client, v)}): "
                             "the API's champion slot needs race-aware thresholds")


def rollback_target(client, name: str = REGISTERED_MODEL) -> int:
    """The version to roll back to: the last earlier champion in the history that is still eligible,
    otherwise the newest other eligible version (older first preferred: it served before)."""
    current = current_champion(client, name)
    candidates = [v for v in reversed(history(client, name)) if v != current]
    others = sorted((r["version"] for r in versions_table(client, name) if r["version"] != current),
                    key=lambda v: (current is not None and v > current, -v))
    for v in candidates + others:
        try:
            check_eligible(client, v, name)
            return v
        except PromotionError:
            continue
    raise PromotionError("no other version passes the fairness gate: nothing to roll back to. "
                         "Retrain (uv run compas-pipeline) and promote the new version if it passes.")


def set_champion(client, version: int, reason: str, action: str, name: str = REGISTERED_MODEL) -> dict:
    """Move @champion to `version` (after the checks) and record who, when and why."""
    check_eligible(client, version, name)
    previous = current_champion(client, name)
    if previous == version:
        raise PromotionError(f"v{version} is already @champion")
    client.set_registered_model_alias(name, "champion", str(version))
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    for key, value in (("promoted_at", now), ("promoted_by", getpass.getuser()),
                       ("promotion_action", action), ("promotion_reason", reason or "-"),
                       ("replaced_version", str(previous) if previous is not None else "-")):
        client.set_model_version_tag(name, str(version), key, value)
    past = history(client, name)
    if previous is not None and (not past or past[-1] != previous):
        past.append(previous)
    past.append(version)
    client.set_registered_model_tag(name, HISTORY_TAG, ",".join(str(v) for v in past[-20:]))
    return {"action": action, "from": previous, "to": version, "reason": reason, "at": now}


def rollback(client, reason: str, name: str = REGISTERED_MODEL) -> dict:
    return set_champion(client, rollback_target(client, name), reason, "rollback", name)


def promote(client, version: int, reason: str, name: str = REGISTERED_MODEL) -> dict:
    return set_champion(client, version, reason, "promote", name)


def reload_api(url: str) -> dict:
    """Ask the running API to load the new @champion (POST /api/admin/reload)."""
    req = urllib.request.Request(url.rstrip("/") + "/api/admin/reload", data=b"{}",
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def print_table(rows: list[dict]) -> None:
    print(f"{'version':>7}  {'aliases':<22} {'model':<28} {'EOD':>6}  {'gate':<5} last move")
    for r in rows:
        eod = f"{r['eod']:.3f}" if r["eod"] is not None else "-"
        moved = f"{r['promoted']} ({r['reason']})" if r["promoted"] else ""
        print(f"{r['version']:>7}  {', '.join('@' + a for a in r['aliases']):<22} "
              f"{(r['model'] or '?'):<28} {eod:>6}  {r['gate']:<5} {moved}")


def main(argv: list[str] | None = None) -> None:
    import mlflow
    from mlflow import MlflowClient

    parser = argparse.ArgumentParser(prog="compas-model",
                                     description="Show, promote or roll back the @champion model version.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="list versions, aliases, EOD and fairness gate")
    rb = sub.add_parser("rollback", help="move @champion back to the previous version that passed the gate")
    pr = sub.add_parser("promote", help="move @champion to a given version (must pass the gate)")
    pr.add_argument("version", type=int)
    for p in (rb, pr):
        p.add_argument("--reason", default="", help="why (stored on the model version)")
        p.add_argument("--reload", metavar="URL", help="API to reload afterwards, e.g. http://localhost:8000")
    args = parser.parse_args(argv)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    if args.command == "status":
        print_table(versions_table(client))
        print(f"\nchampion history: {history(client) or '-'}")
        return
    try:
        move = rollback(client, args.reason) if args.command == "rollback" else promote(client, args.version,
                                                                                         args.reason)
    except PromotionError as e:
        sys.exit(f"Refused: {e}")
    print(f"{move['action']}: @champion v{move['from']} -> v{move['to']}  ({move['reason'] or 'no reason given'})")
    if args.reload:
        loaded = reload_api(args.reload)
        print(f"API reloaded: {loaded['versions']}")
    else:
        print("The running API still serves the old version: restart it, or rerun with --reload <API URL>.")
    print()
    print_table(versions_table(client))


if __name__ == "__main__":
    main()
