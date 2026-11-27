"""Shared figure style, plots and Markdown tables for the result reports."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from .metrics import roc_auc

# Colours: a categorical order checked for colour-blind separation; text and
# axes stay in neutral ink so identity never rests on a pale colour alone.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

NAMES = {
    "base_rate": "Base rate",
    "bet_size_gto": "Bet size, GTO rule",
    "bet_size": "Bet size, learned",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "lightgbm_pooled": "LightGBM + Pluribus",
    "logreg_hist": "Logistic regression + history",
    "lightgbm_hist": "LightGBM + history",
    "lightgbm (HandHQ only, zero-shot)": "LightGBM, HandHQ only (no Pluribus in training)",
    "lightgbm (Pluribus only, CV)": "LightGBM, Pluribus only (cross-validated)",
}


def name(key: str) -> str:
    if key.startswith("lightgbm pooled"):
        return "LightGBM, HandHQ + Pluribus (cross-validated)"
    return NAMES.get(key, key)


def use_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 160, "savefig.dpi": 160,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
    })


def roc_pr_figure(y, preds: dict, path: str, title: str) -> None:
    """ROC and precision-recall curves, one line per model (at most 5)."""
    use_style()
    y = np.asarray(y)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    a.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    b.axhline(y.mean(), color=AXIS, linewidth=1)
    for k, (label, p) in enumerate(preds.items()):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        c = SERIES[k]
        a.plot(fpr, tpr, color=c, label=f"{label}  (AUC {roc_auc(y, p):.3f})")
        b.plot(rec[:-1], prec[:-1], color=c, label=label)
    a.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1),
          title="ROC curve")
    b.set(xlabel="Recall (share of bluffs found)", ylabel="Precision (share of flagged bets that are bluffs)",
          xlim=(0, 1), ylim=(0, min(1.0, max(0.6, 2.2 * y.mean()))), title="Precision-recall curve")
    a.text(0.62, 0.56, "chance", color=MUTED, fontsize=8, rotation=38)
    b.text(0.5, y.mean() - 0.012, f"bluff rate {y.mean():.2f} (what random flagging gets)", color=MUTED,
           fontsize=8, ha="center", va="top")
    a.legend(loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def interval_figure(panels: dict, path: str, xlabel: str, reference: tuple | None = None,
                    title: str | None = None) -> None:
    """Dot-and-interval chart.  panels: {panel title: [(label, estimate, low, high), ...]}."""
    use_style()
    rows = max(len(v) for v in panels.values())
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 0.42 * rows + 1.6), sharey=False)
    axes = np.atleast_1d(axes)
    lo_all = min(r[2] for v in panels.values() for r in v)
    hi_all = max(r[3] for v in panels.values() for r in v)
    pad = 0.04 * (hi_all - lo_all)
    for ax, (ptitle, data) in zip(axes, panels.items()):
        ypos = np.arange(len(data))[::-1]
        for yy, (label, est, lo, hi) in zip(ypos, data):
            ax.plot([lo, hi], [yy, yy], color=SERIES[0], linewidth=2)
            ax.plot([est], [yy], "o", color=SERIES[0], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.text(hi_all + pad * 1.5, yy, f"{est:.3f}", va="center", ha="left", color=INK, fontsize=9)
        if reference:
            ax.axvline(reference[0], color=MUTED, linewidth=1)
            ax.text(reference[0] + pad * 0.6, len(data) - 0.42, reference[1], color=INK2, fontsize=8,
                    ha="left", va="bottom")
        ax.set_yticks(ypos)
        ax.set_yticklabels([r[0] for r in data])
        ax.set_ylim(-0.6, len(data) - 0.1)
        ax.set_xlim(min(lo_all, reference[0] if reference else lo_all) - pad, hi_all + pad * 6)
        ax.set(xlabel=xlabel, title=ptitle)
        ax.grid(axis="y", visible=False)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration_figure(panels: dict, path: str, title: str | None = None) -> None:
    """Reliability curves.  panels: {panel title: {label: [(pred, observed, n), ...]}}."""
    use_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.7))
    axes = np.atleast_1d(axes)
    for ax, (ptitle, curves) in zip(axes, panels.items()):
        top = max(max(max(p, o) for p, o, _ in t) for t in curves.values())
        top = min(1.0, top * 1.12)
        ax.plot([0, top], [0, top], color=AXIS, linewidth=1)
        ax.text(top * 0.90, top * 0.955, "perfect", color=MUTED, fontsize=8, rotation=45, ha="center")
        for k, (label, table) in enumerate(curves.items()):
            pr, ob = [t[0] for t in table], [t[1] for t in table]
            ax.plot(pr, ob, "-o", color=SERIES[k], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=label)
        ax.set(xlabel="Predicted bluff probability", ylabel="Observed bluff rate", xlim=(0, top), ylim=(0, top),
               title=ptitle)
        ax.set_aspect("equal")
        if len(curves) > 1:
            ax.legend(loc="lower right")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bar_figure(labels: list, values: list, path: str, xlabel: str, title: str, fmt: str = "{:.3f}",
               xmin: float = 0.0, percent_axis: bool = False) -> None:
    """Horizontal bars, one series, value written at each bar's end."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(labels) + 1.5))
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, [v - xmin for v in values], left=xmin, height=0.55, color=SERIES[0])
    span = max(values) - xmin
    for yy, v in zip(ypos, values):
        ax.text(v + span * 0.012, yy, fmt.format(v), va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(xmin, max(values) + span * 0.12)
    ax.set(xlabel=xlabel, title=title)
    if percent_axis:
        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _ci(v) -> str:
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


def metrics_table(res: dict, order: list | None = None, reference: str = "bet_size") -> str:
    """Markdown table from an evaluate() result ({'models': {name: metrics}})."""
    models = res["models"]
    order = [m for m in (order or list(models)) if m in models]
    has_gain = any(f"roc_auc_gain_vs_{reference}" in models[m].get("ci95", {}) for m in order)
    head = "| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Accuracy | Brier | ECE |"
    sep = "|---|---|---|---|---|---|"
    if has_gain:
        head += f" ROC-AUC gain over {name(reference).lower()} (95% CI) |"
        sep += "---|"
    lines = [head, sep]
    for m in order:
        r = models[m]
        ci = r.get("ci95", {})
        line = (f"| {name(m)} | {r['roc_auc']:.3f} {_ci(ci['roc_auc']) if 'roc_auc' in ci else ''} "
                f"| {r['pr_auc']:.3f} {_ci(ci['pr_auc']) if 'pr_auc' in ci else ''} "
                f"| {r['accuracy']:.3f} | {r['brier']:.4f} | {r['ece']:.3f} |")
        if has_gain:
            g = ci.get(f"roc_auc_gain_vs_{reference}")
            line += f" {g['ci'][0]:+.3f} to {g['ci'][1]:+.3f} |" if g else " – |"
        lines.append(line)
    return "\n".join(lines)
