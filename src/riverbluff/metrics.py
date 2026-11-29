"""Evaluation metrics, bootstrap confidence intervals, calibration."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via the rank-sum identity (ties get average rank)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins of predicted probability."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, min(bins, len(order))):
        if len(chunk):
            total += len(chunk) * abs(y[chunk].mean() - p[chunk].mean())
    return float(total / len(y))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10):
    """(mean predicted, observed bluff rate, count) per equal-count bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    return [(float(p[c].mean()), float(y[c].mean()), int(len(c)))
            for c in np.array_split(order, min(bins, len(order))) if len(c)]


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    eps = 1e-7
    pc = np.clip(p, eps, 1 - eps)
    return {
        "roc_auc": roc_auc(y, p),
        "pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "accuracy": float(((p >= threshold) == (y == 1)).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "ece": ece(y, p),
    }


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], reference: str | None = None,
              n_boot: int = 1000, seed: int = 0, max_rows: int | None = 200_000,
              groups: np.ndarray | None = None) -> dict:
    """Percentile-bootstrap 95% CIs for every model, on shared resamples.

    Because all models are scored on the same resampled rows, the difference to
    `reference` gets its own CI and a one-sided p-value (share of resamples in
    which the model is not better than the reference).

    groups: resample whole groups (hands) instead of rows, so two bets from the
    same hand always travel together.
    max_rows: for very large evaluation sets, bootstrap a fixed random subsample
    of this many rows (the point estimates elsewhere still use every row).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n = len(y)
    if max_rows and n > max_rows:
        keep = rng.choice(n, max_rows, replace=False)
        y = y[keep]
        preds = {k: np.asarray(v)[keep] for k, v in preds.items()}
        groups = None if groups is None else np.asarray(groups)[keep]
        n = max_rows
    names = list(preds)
    stats = {m: {k: [] for k in ("roc_auc", "pr_auc", "accuracy", "brier")} for m in names}

    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(inv))]
        members = [order[bounds[g] : bounds[g + 1]] for g in range(len(bounds) - 1)]

    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for m in names:
            pb = np.asarray(preds[m])[idx]
            s = stats[m]
            s["roc_auc"].append(roc_auc(yb, pb))
            s["pr_auc"].append(average_precision_score(yb, pb))
            s["accuracy"].append(((pb >= 0.5) == (yb == 1)).mean())
            s["brier"].append(np.mean((pb - yb) ** 2))

    out = {}
    for m in names:
        out[m] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                  for k, v in stats[m].items()}
        if reference and m != reference:
            for k, better_is_higher in (("roc_auc", True), ("pr_auc", True), ("brier", False)):
                d = np.array(stats[m][k]) - np.array(stats[reference][k])
                if not better_is_higher:
                    d = -d
                out[m][f"{k}_gain_vs_{reference}"] = {
                    "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "p_not_better": float((d <= 0).mean()),
                }
    return out


def pairwise_auc(y, preds: dict, groups=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """ROC-AUC difference between every pair of models, with a 95% bootstrap interval.

    All models are scored on the same resamples (whole hands when `groups` is given),
    so each difference is a paired comparison.  Returns {(a, b): {"diff", "ci"}} for
    AUC(a) - AUC(b); the difference is significant at the 5% level when the interval
    does not contain zero.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    names = list(preds)
    P = {m: np.asarray(preds[m]) for m in names}
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(inv))]
        members = [order[bounds[g] : bounds[g + 1]] for g in range(len(bounds) - 1)]
    samples = {m: [] for m in names}
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for m in names:
            samples[m].append(roc_auc(yb, P[m][idx]))
    S = {m: np.asarray(v) for m, v in samples.items()}
    point = {m: roc_auc(y, P[m]) for m in names}
    out = {}
    for a in names:
        for b in names:
            if a != b:
                d = S[a] - S[b]
                out[(a, b)] = {"diff": float(point[a] - point[b]),
                               "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def bluff_catcher_ev(y, p, call_bb, win_bb, n_boot: int = 0, seed: int = 0) -> dict:
    """What the predictions are worth to the player facing the bet.

    The player holds a bluff-catcher: it beats every bluff and loses to every
    value bet.  They call exactly when the predicted bluff probability is above
    the pot odds, call / (pot + call).  Returns the average result in big blinds
    per river bet faced (folding = 0) and how often the rule calls.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    call_bb, win_bb = np.asarray(call_bb, float), np.asarray(win_bb, float)
    calls = p > call_bb / (win_bb + call_bb)
    result = np.where(calls, y * win_bb - (1 - y) * call_bb, 0.0)
    out = {"ev_bb": float(result.mean()), "call_rate": float(calls.mean())}
    if n_boot:
        rng = np.random.default_rng(seed)
        means = [result[rng.integers(0, len(result), len(result))].mean() for _ in range(n_boot)]
        out["ci95"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out
