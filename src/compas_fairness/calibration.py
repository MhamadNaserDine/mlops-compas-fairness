"""Step e: calibration per group = observed recidivism rate in each score bin.

Vendor score: one bin per decile (1..10).
Own logistic regression: 10 probability bins of width 0.1.
Evaluated on the TEST split only. Data source: ProPublica compas-analysis (2016).
"""
import json

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compas_fairness import config as cfg
from compas_fairness.train_logreg import FEATURES, MODEL_PATH

# Same color + marker for each group in every figure of the project
GROUP_STYLE = {
    "African-American": {"color": "#257de0", "marker": "o"},
    "Caucasian": {"color": "#f47230", "marker": "s"},
}
GRAY = "#8a8a8a"
plt.rcParams.update({
    "text.color": "#333333", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.edgecolor": "#bbbbbb", "font.size": 10,
})


def wilson_ci(k: int, n: int, z: float = 1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def calibration_table(bins, y, groups, score=None) -> pd.DataFrame:
    """Observed recidivism rate per (group, bin), with n and 95% CI."""
    df = pd.DataFrame({"bin": np.asarray(bins), "y": np.asarray(y),
                       "group": np.asarray(groups)})
    if score is not None:
        df["score"] = np.asarray(score)
    rows = []
    for (g, b), d in df.groupby(["group", "bin"]):
        n, k = len(d), int(d["y"].sum())
        lo, hi = wilson_ci(k, n)
        row = {"group": g, "bin": b, "n": n, "recidivists": k,
               "observed_rate": k / n, "ci_low": lo, "ci_high": hi}
        if score is not None:
            row["mean_predicted"] = d["score"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["group", "bin"]).reset_index(drop=True)


def between_group_gap(t: pd.DataFrame) -> float:
    """Weighted mean |observed rate AA - observed rate Caucasian| over shared bins."""
    rate = t.pivot(index="bin", columns="group", values="observed_rate").dropna()
    n = t.pivot(index="bin", columns="group", values="n").loc[rate.index].sum(axis=1)
    gap = (rate[cfg.GROUPS[0]] - rate[cfg.GROUPS[1]]).abs()
    return float((gap * n).sum() / n.sum())


def ece_by_group(t: pd.DataFrame) -> dict:
    """Expected calibration error per group: weighted |observed - predicted|."""
    out = {}
    for g, d in t.groupby("group"):
        out[g] = float((d["n"] * (d["observed_rate"] - d["mean_predicted"]).abs()).sum()
                       / d["n"].sum())
    return out


def plot_calibration(t, title, xlabel, path, threshold, bar_width,
                     point_offset=0.0, diagonal=False, xticks=None, xlim=None):
    fig, (ax, axn) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    )
    if diagonal:
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=GRAY, label="Perfect calibration")

    for i, g in enumerate(cfg.GROUPS):
        d = t[t["group"] == g].sort_values("bin")
        st = GROUP_STYLE[g]
        sign = -1 if i == 0 else 1
        yerr = [d["observed_rate"] - d["ci_low"], d["ci_high"] - d["observed_rate"]]
        ax.errorbar(
            d["x"] + sign * point_offset, d["observed_rate"], yerr=yerr,
            color=st["color"], marker=st["marker"], markersize=7, linewidth=2,
            elinewidth=1, capsize=3, markeredgecolor="white", markeredgewidth=1.2,
            label=f"{g} (n={int(d['n'].sum())})",
        )
        axn.bar(d["bin_center"] + sign * bar_width / 2, d["n"],
                width=bar_width * 0.9, color=st["color"])

    for a in (ax, axn):
        a.axvline(threshold, color=GRAY, ls=":", lw=1)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
    ax.text(threshold, 0.98, "  high-risk cut-off", color=GRAY, va="top", fontsize=9)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed two-year recidivism rate")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    axn.set_ylabel("n (test)")
    axn.set_xlabel(xlabel)
    if xticks is not None:
        axn.set_xticks(xticks)
    if xlim is not None:
        axn.set_xlim(*xlim)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def vendor_calibration(test: pd.DataFrame) -> pd.DataFrame:
    t = calibration_table(test[cfg.VENDOR_SCORE], test[cfg.TARGET], test[cfg.SENSITIVE])
    t["x"] = t["bin"]
    t["bin_center"] = t["bin"]
    return t


def logreg_calibration(test: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(test[FEATURES])[:, 1]
    bins = np.clip((proba * 10).astype(int), 0, 9)       # 0 -> [0,0.1), ..., 9 -> [0.9,1]
    t = calibration_table(bins, test[cfg.TARGET], test[cfg.SENSITIVE], score=proba)
    t["bin_range"] = t["bin"].map(lambda b: f"{b/10:.1f}-{(b+1)/10:.1f}")
    t["x"] = t["mean_predicted"]
    t["bin_center"] = t["bin"] / 10 + 0.05
    return t


def print_side_by_side(t: pd.DataFrame, label_col: str):
    wide = t.pivot(index=label_col, columns="group", values=["observed_rate", "n"])
    wide.columns = [f"{m}_{g}" for m, g in wide.columns]
    print(wide.round(3).to_string())


def main():
    test = pd.read_csv(cfg.TEST_CSV)
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # --- Vendor score ---
    tv = vendor_calibration(test)
    tv.to_csv(cfg.TABLES_DIR / "calibration_vendor.csv", index=False)
    print("Vendor decile_score: observed recidivism rate per decile (TEST)")
    print_side_by_side(tv, "bin")
    plot_calibration(
        tv, "Vendor COMPAS decile_score: observed recidivism per decile, by group (test split)",
        "decile_score", cfg.FIGURES_DIR / "calibration_vendor.png",
        threshold=4.5, bar_width=0.38, point_offset=0.08, xticks=range(1, 11),
    )

    # --- Own logistic regression ---
    tl = logreg_calibration(test)
    tl.to_csv(cfg.TABLES_DIR / "calibration_logreg.csv", index=False)
    print("\nLogistic regression: observed recidivism rate per probability bin (TEST)")
    print_side_by_side(tl, "bin_range")
    plot_calibration(
        tl, "Own logistic regression: observed vs predicted recidivism, by group (test split)",
        "Predicted probability of two-year recidivism",
        cfg.FIGURES_DIR / "calibration_logreg.png",
        threshold=0.5, bar_width=0.045, diagonal=True,
        xticks=np.round(np.arange(0, 1.01, 0.1), 1), xlim=(0, 1),
    )

    # --- One-number summaries ---
    summary = {
        "vendor_between_group_gap": between_group_gap(tv),
        "logreg_between_group_gap": between_group_gap(tl),
        "logreg_ece": ece_by_group(tl),
    }
    with open(cfg.TABLES_DIR / "calibration_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nCalibration summary:")
    print(f"  Vendor: weighted gap between groups' observed rates = "
          f"{summary['vendor_between_group_gap']:.3f}")
    print(f"  LogReg: weighted gap between groups' observed rates = "
          f"{summary['logreg_between_group_gap']:.3f}")
    for g, v in summary["logreg_ece"].items():
        print(f"  LogReg ECE {g:<17} = {v:.3f}")


if __name__ == "__main__":
    main()
