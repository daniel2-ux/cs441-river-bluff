"""Step 3: train the models, run the proposal's experiments, save the final models.

Data roles
  train     HandHQ, 1-17 July 2009   fit
  val       HandHQ, 18-20 July       early stopping and hyper-parameter choice
  devtest   HandHQ, 21-26 July       development results (NOT the project's test set)
  pluribus  10k full-information hands: zero-shot check and cross-validated pooling

The project's real test set is the hand-collected one (see test_data/README.md);
it is only ever touched by scripts/06_evaluate_test.py.

Writes reports/results.json, data/processed/predictions.parquet, models/*.joblib

    python scripts/03_train.py            # full run (~25 min on a 10-core laptop)
    python scripts/03_train.py --quick    # smoke test on a small sample
"""
import argparse
import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from riverbluff.data import ROOT, load_labeled, pluribus_sessions, split_masks
from riverbluff.features import build_features, feature_groups, labels, split_feature_names
from riverbluff.metrics import bootstrap, calibration_table, point_metrics, roc_auc
from riverbluff.models import (BaseRate, BetSizeBinned, BetSizeGTO, make_lightgbm, make_logreg,
                               make_random_forest, make_xgboost, predict)

SEED = 0
REPORTS = os.path.join(ROOT, "reports")
MODELS = os.path.join(ROOT, "models")
T0 = time.time()

# A deliberately small, regularised tree model.  It gives up a little accuracy on
# 2009 online hands but carries over better to a different player pool.
SMALL_LGBM = dict(num_leaves=15, min_child_samples=200, colsample_bytree=0.6, reg_lambda=10.0)
TINY_LGBM = dict(num_leaves=7, min_child_samples=20, colsample_bytree=0.5, reg_lambda=5.0,
                 learning_rate=0.03, n_estimators=150)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def save_json(obj, name: str) -> None:
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def fit_lgbm(Xtr, ytr, Xva=None, yva=None, weight=None, **params):
    """LightGBM; with a validation set, stops when validation log-loss stalls."""
    m = make_lightgbm(seed=SEED, **params)
    if Xva is None:
        return m.fit(Xtr, ytr, sample_weight=weight)
    return m.fit(Xtr, ytr, sample_weight=weight, eval_set=[(Xva, yva)],
                 callbacks=[lgb.early_stopping(50, verbose=False)])


def evaluate(y, preds: dict, groups=None, reference="bet_size", n_boot=500) -> dict:
    y = np.asarray(y, float)
    out = {name: point_metrics(y, p) for name, p in preds.items()}
    ref = reference if reference in preds else None
    ci = bootstrap(y, preds, reference=ref, n_boot=n_boot, groups=groups, seed=SEED, max_rows=100_000)
    for name in preds:
        out[name]["ci95"] = ci[name]
    return {"n": int(len(y)), "bluff_rate": float(y.mean()), "models": out}


def tune_lightgbm(X, y, tr_idx, va_idx, n_configs: int, rng) -> tuple[dict, list]:
    """Random search on a training subsample, scored by validation log-loss."""
    sub = rng.choice(tr_idx, min(300_000, len(tr_idx)), replace=False)
    grid = dict(num_leaves=[15, 31, 63, 127], min_child_samples=[50, 100, 300, 1000],
                colsample_bytree=[0.5, 0.7, 0.9], reg_lambda=[0.0, 1.0, 10.0])
    trials = [dict(num_leaves=63, min_child_samples=100, colsample_bytree=0.8, reg_lambda=1.0),
              dict(SMALL_LGBM)]
    while len(trials) < n_configs:
        cand = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        if cand not in trials:
            trials.append(cand)
    table = []
    for params in trials:
        m = fit_lgbm(X.iloc[sub], y[sub], X.iloc[va_idx], y[va_idx], **params)
        pm = point_metrics(y[va_idx], predict(m, X.iloc[va_idx]))
        table.append({**params, "best_iteration": int(m.best_iteration_),
                      "val_log_loss": pm["log_loss"], "val_roc_auc": pm["roc_auc"]})
        log(f"  lgbm trial {params} -> val logloss {pm['log_loss']:.4f} auc {pm['roc_auc']:.4f}")
    best = min(table, key=lambda r: r["val_log_loss"])
    return {k: best[k] for k in grid}, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sample, few bootstrap rounds")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    n_boot = 100 if args.quick else 500
    os.makedirs(MODELS, exist_ok=True)

    d = load_labeled()
    masks = split_masks(d)
    if args.quick:
        keep = np.zeros(len(d), bool)
        for name, m in masks.items():
            idx = np.where(m)[0]
            keep[idx if name == "pluribus" else rng.choice(idx, min(len(idx), 40_000), replace=False)] = True
        d = d[keep].reset_index(drop=True)
        masks = split_masks(d)
    X = build_features(d)
    base, hist = split_feature_names(X)
    allf = base + hist
    idx = {k: np.where(v)[0] for k, v in masks.items()}
    tr, va, te, pl = idx["train"], idx["val"], idx["devtest"], idx["pluribus"]
    trva = np.r_[tr, va]
    uid = d["uid"].to_numpy()
    log(f"rows: train={len(tr):,} val={len(va):,} devtest={len(te):,} pluribus={len(pl):,}; "
        f"{len(base)} public features + {len(hist)} history features")

    results: dict = {"splits": {k: int(len(v)) for k, v in idx.items()},
                     "features": {"base": base, "history": hist, "groups": feature_groups(allf)}}
    y = labels(d, 0.5).to_numpy()
    results["bluff_rate"] = {k: {str(t): float((d["hs"].to_numpy()[v] < t).mean()) for t in (0.5, 0.6, 0.7)}
                             for k, v in idx.items()}

    # ------------------------------------------------------------------ E1
    log("E1: model comparison (bluff = HS < 0.5, public features only)")
    fitted: dict = {}   # name -> (model, feature columns)
    fitted["base_rate"] = (BaseRate().fit(X.iloc[tr], y[tr]), base)
    fitted["bet_size_gto"] = (BetSizeGTO().fit(X.iloc[tr]), base)
    fitted["bet_size"] = (BetSizeBinned().fit(X.iloc[tr], y[tr]), base)

    sub = rng.choice(tr, min(300_000, len(tr)), replace=False)
    c_table = []
    for C in (0.01, 0.1, 1.0):
        m = make_logreg(C).fit(X.iloc[sub][base], y[sub])
        c_table.append({"C": C, "val_log_loss": point_metrics(y[va], predict(m, X.iloc[va][base]))["log_loss"]})
    best_c = min(c_table, key=lambda r: r["val_log_loss"])["C"]
    fitted["logreg"] = (make_logreg(best_c).fit(X.iloc[tr][base], y[tr]), base)
    log(f"  logreg C={best_c}")

    rf_table = []
    for leaf in (20, 100):
        m = make_random_forest(SEED, n_estimators=100, min_samples_leaf=leaf).fit(X.iloc[tr][base], y[tr])
        rf_table.append({"min_samples_leaf": leaf,
                         "val_log_loss": point_metrics(y[va], predict(m, X.iloc[va][base]))["log_loss"]})
    best_leaf = min(rf_table, key=lambda r: r["val_log_loss"])["min_samples_leaf"]
    fitted["random_forest"] = (make_random_forest(SEED, min_samples_leaf=best_leaf).fit(X.iloc[tr][base], y[tr]), base)
    log(f"  random forest min_samples_leaf={best_leaf}")

    lgb_params, lgb_table = tune_lightgbm(X[base], y, tr, va, 4 if args.quick else 10, rng)
    m = fit_lgbm(X.iloc[tr][base], y[tr], X.iloc[va][base], y[va], **lgb_params)
    lgb_iters = int(m.best_iteration_)
    fitted["lightgbm"] = (m, base)
    log(f"  lightgbm {lgb_params} best_iteration={lgb_iters}")

    xg = make_xgboost(SEED).fit(X.iloc[tr][base], y[tr], eval_set=[(X.iloc[va][base], y[va])], verbose=False)
    xgb_iters = int(xg.best_iteration) + 1
    fitted["xgboost"] = (xg, base)
    log(f"  xgboost best_iteration={xgb_iters}")

    # ------------------------------------------------------------------ E2
    log("E2: adding player-history features")
    fitted["logreg_hist"] = (make_logreg(best_c).fit(X.iloc[tr][allf], y[tr]), allf)
    m = fit_lgbm(X.iloc[tr][allf], y[tr], X.iloc[va][allf], y[va], **lgb_params)
    lgb_hist_iters = int(m.best_iteration_)
    fitted["lightgbm_hist"] = (m, allf)

    # ------------------------------------------------------------------ E3
    log("E3: adding full-information Pluribus hands (selection bias / player-pool shift)")
    sessions = pluribus_sessions(d).to_numpy()
    folds = list(GroupKFold(5).split(pl, y[pl], sessions))
    hq_sub = rng.choice(tr, min(300_000, len(tr)), replace=False)
    hq_iters = {"tuned": max(50, lgb_iters // 2), "small": 400}
    hq_params = {"tuned": lgb_params, "small": SMALL_LGBM}

    def pooled_fit(pl_rows, weight, kind, hq_rows=hq_sub, n_estimators=None):
        """HandHQ rows at weight 1 plus Pluribus rows sharing `weight` x the HandHQ total."""
        rows = np.r_[hq_rows, pl_rows]
        w = np.r_[np.ones(len(hq_rows)), np.full(len(pl_rows), weight * len(hq_rows) / len(pl_rows))]
        return fit_lgbm(X.iloc[rows][base], y[rows], weight=w,
                        **{**hq_params[kind], "n_estimators": n_estimators or hq_iters[kind]})

    cv_preds = {"lightgbm (HandHQ only, zero-shot)": predict(fitted["lightgbm"][0], X.iloc[pl][base]),
                "bet_size": predict(fitted["bet_size"][0], X.iloc[pl]),
                "bet_size_gto": predict(fitted["bet_size_gto"][0], X.iloc[pl])}
    oof = np.zeros(len(pl))
    for a, b in folds:
        oof[b] = predict(fit_lgbm(X.iloc[pl[a]][base], y[pl[a]], **TINY_LGBM), X.iloc[pl[b]][base])
    cv_preds["lightgbm (Pluribus only, CV)"] = oof

    pool_table = []
    for kind in ("small", "tuned"):
        for w in (0.03, 0.1, 0.3):
            oof = np.zeros(len(pl))
            for a, b in folds:
                oof[b] = predict(pooled_fit(pl[a], w, kind), X.iloc[pl[b]][base])
            in_domain = roc_auc(y[va], predict(pooled_fit(pl, w, kind), X.iloc[va][base]))
            cross = roc_auc(y[pl], oof)
            pool_table.append({"capacity": kind, "pluribus_weight": w, "pluribus_cv_auc": cross,
                               "handhq_val_auc": in_domain, "mean_auc": (cross + in_domain) / 2})
            cv_preds[f"lightgbm pooled ({kind}, w={w}, CV)"] = oof
            log(f"  pooled {kind} w={w}: Pluribus CV auc {cross:.4f}, HandHQ val auc {in_domain:.4f}")
    best_pool = max(pool_table, key=lambda r: r["mean_auc"])
    pool_kind, pool_w = best_pool["capacity"], best_pool["pluribus_weight"]
    pooled_name = f"lightgbm pooled ({pool_kind}, w={pool_w}, CV)"
    log(f"  chosen pooled recipe: capacity={pool_kind}, weight={pool_w}")

    # Pooled model for the HandHQ dev-test table: full HandHQ train + all Pluribus.
    pooled_iters = int(hq_iters[pool_kind] * (len(tr) / len(hq_sub)) ** 0.5)
    fitted["lightgbm_pooled"] = (pooled_fit(pl, pool_w, pool_kind, hq_rows=tr, n_estimators=pooled_iters), base)

    # Does the label depend on whether the bet was called, once public features are known?
    resp = d["response"].to_numpy()[pl]
    p_cv = cv_preds["lightgbm (Pluribus only, CV)"]
    resid = y[pl] - p_cv
    boot = np.random.default_rng(SEED)
    called, folded = np.where(resp == "called")[0], np.where(resp == "folded")[0]
    gaps = [resid[boot.choice(folded, len(folded))].mean() - resid[boot.choice(called, len(called))].mean()
            for _ in range(2000)]
    selection = {
        "by_response": {r: {"n": int((resp == r).sum()), "bluff_rate": float(y[pl][resp == r].mean()),
                            "mean_hs": float(d["hs"].to_numpy()[pl][resp == r].mean()),
                            "auc_handhq_model": roc_auc(y[pl][resp == r], cv_preds["lightgbm (HandHQ only, zero-shot)"][resp == r]),
                            "auc_pooled_cv": roc_auc(y[pl][resp == r], cv_preds[pooled_name][resp == r]),
                            "mean_pred_handhq_model": float(cv_preds["lightgbm (HandHQ only, zero-shot)"][resp == r].mean())}
                        for r in ("called", "folded", "raised")},
        "folded_minus_called_bluff_rate_given_features": {
            "estimate": float(resid[folded].mean() - resid[called].mean()),
            "ci95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]},
    }
    # Train on called bets only vs. an equally sized sample of all bets; score on folded bets.
    sel_rows = []
    uniq = np.unique(sessions)
    for rep in range(1 if args.quick else 10):
        r2 = np.random.default_rng(100 + rep)
        fold_of = dict(zip(uniq, r2.permutation(len(uniq)) % 5))   # fresh session folds each repeat
        fold = np.array([fold_of[s] for s in sessions])
        p_called, p_all = np.full(len(pl), np.nan), np.full(len(pl), np.nan)
        for k in range(5):
            a, b = np.where(fold != k)[0], np.where(fold == k)[0]
            a_called = a[resp[a] == "called"]
            a_any = r2.choice(a, len(a_called), replace=False)
            tiny = {**TINY_LGBM, "random_state": rep}
            p_called[b] = predict(fit_lgbm(X.iloc[pl[a_called]][base], y[pl[a_called]], **tiny), X.iloc[pl[b]][base])
            p_all[b] = predict(fit_lgbm(X.iloc[pl[a_any]][base], y[pl[a_any]], **tiny), X.iloc[pl[b]][base])
        f = resp == "folded"
        sel_rows.append({"auc_trained_on_called": roc_auc(y[pl][f], p_called[f]),
                         "auc_trained_on_all": roc_auc(y[pl][f], p_all[f]),
                         "mean_pred_trained_on_called": float(p_called[f].mean()),
                         "mean_pred_trained_on_all": float(p_all[f].mean()),
                         "actual_bluff_rate": float(y[pl][f].mean())})
    selection["called_only_vs_all_on_folded_bets"] = pd.DataFrame(sel_rows).mean().to_dict()
    selection["called_only_vs_all_on_folded_bets"]["repeats"] = len(sel_rows)

    # ------------------------------------------------------------------ scores
    log("scoring dev-test and Pluribus with bootstrap confidence intervals")
    order = ["base_rate", "bet_size_gto", "bet_size", "logreg", "random_forest", "xgboost", "lightgbm",
             "lightgbm_pooled", "logreg_hist", "lightgbm_hist"]
    dev_preds = {n: predict(fitted[n][0], X.iloc[te][fitted[n][1]]) for n in order}
    results["E1_E2_devtest"] = evaluate(y[te], dev_preds, groups=uid[te], n_boot=n_boot)
    results["E1_E2_devtest"]["lightgbm_hist_vs_lightgbm"] = bootstrap(
        y[te], {k: dev_preds[k] for k in ("lightgbm", "lightgbm_hist")}, reference="lightgbm",
        n_boot=n_boot, groups=uid[te], seed=SEED, max_rows=100_000)["lightgbm_hist"]
    zero_shot = {n: predict(fitted[n][0], X.iloc[pl][fitted[n][1]]) for n in order if n != "lightgbm_pooled"}
    results["E1_pluribus_zero_shot"] = evaluate(y[pl], zero_shot, groups=uid[pl], n_boot=1000 if not args.quick else 100)
    results["E3_pluribus"] = evaluate(y[pl], cv_preds, groups=uid[pl], n_boot=1000 if not args.quick else 100)
    results["E3_pluribus"]["pooling_grid"] = pool_table
    results["E3_pluribus"]["chosen"] = {"capacity": pool_kind, "pluribus_weight": pool_w, "name": pooled_name}
    results["E3_pluribus"]["selection"] = selection
    results["tuning"] = {"logreg": c_table, "random_forest": rf_table, "lightgbm": lgb_table,
                         "lightgbm_best": lgb_params, "lightgbm_iterations": lgb_iters,
                         "xgboost_iterations": xgb_iters}
    results["calibration"] = {
        "devtest": {n: calibration_table(y[te], dev_preds[n]) for n in ("logreg", "random_forest", "lightgbm", "lightgbm_pooled", "lightgbm_hist")},
        "pluribus": {n: calibration_table(y[pl], p) for n, p in
                     (("lightgbm (HandHQ only, zero-shot)", cv_preds["lightgbm (HandHQ only, zero-shot)"]),
                      (pooled_name, cv_preds[pooled_name]),
                      ("lightgbm (Pluribus only, CV)", cv_preds["lightgbm (Pluribus only, CV)"]))},
    }
    gain = fitted["lightgbm"][0].booster_.feature_importance("gain")
    results["importance_gain"] = dict(sorted(zip(base, (gain / gain.sum()).tolist()), key=lambda kv: -kv[1]))
    gain = fitted["lightgbm_hist"][0].booster_.feature_importance("gain")
    results["importance_gain_hist"] = dict(sorted(zip(allf, (gain / gain.sum()).tolist()), key=lambda kv: -kv[1]))
    save_json(results, "results.json")

    pred = pd.DataFrame({"set": "devtest", "uid": uid[te], "y": y[te], "response": d["response"].to_numpy()[te],
                         **{f"p_{n}": p for n, p in dev_preds.items()}})
    pred_pl = pd.DataFrame({"set": "pluribus", "uid": uid[pl], "y": y[pl], "response": resp,
                            **{f"p_{n}": p for n, p in zero_shot.items()},
                            "p_lightgbm_pooled": cv_preds[pooled_name],
                            "p_lightgbm_pluribus_only": cv_preds["lightgbm (Pluribus only, CV)"]})
    pd.concat([pred, pred_pl], ignore_index=True).to_parquet(
        os.path.join(ROOT, "data/processed/predictions.parquet"), index=False)

    # ------------------------------------------------------------------ E4
    log("E4: sensitivity to the bluff threshold (HS < 0.5 / 0.6 / 0.7)")
    results["E4_thresholds"] = {}
    for thr in (0.5, 0.6, 0.7):
        yt = labels(d, thr).to_numpy()
        models_t = {
            "base_rate": BaseRate().fit(X.iloc[tr], yt[tr]),
            "bet_size": BetSizeBinned().fit(X.iloc[tr], yt[tr]),
            "logreg": make_logreg(best_c).fit(X.iloc[sub][base], yt[sub]),
            "lightgbm": fit_lgbm(X.iloc[tr][base], yt[tr], X.iloc[va][base], yt[va], **lgb_params),
        }
        pt = {n: predict(m, X.iloc[te] if n in ("base_rate", "bet_size") else X.iloc[te][base]) for n, m in models_t.items()}
        pp = {n: predict(m, X.iloc[pl] if n in ("base_rate", "bet_size") else X.iloc[pl][base]) for n, m in models_t.items()}
        results["E4_thresholds"][str(thr)] = {
            "devtest": evaluate(yt[te], pt, groups=uid[te], n_boot=max(100, n_boot // 2)),
            "pluribus_zero_shot": evaluate(yt[pl], pp, groups=uid[pl], n_boot=n_boot),
        }
        log(f"  thr={thr}: devtest lightgbm auc {results['E4_thresholds'][str(thr)]['devtest']['models']['lightgbm']['roc_auc']:.4f}")
    save_json(results, "results.json")

    # ------------------------------------------------------------------ E5
    log("E5: which feature groups carry the signal (LightGBM, training subsample)")
    groups = feature_groups(allf)
    ablation = []
    cum: list[str] = []
    for g in ("sizing", "stacks", "position", "line", "board", "history"):
        cum = cum + groups[g]
        m = fit_lgbm(X.iloc[sub][cum], y[sub], X.iloc[va][cum], y[va], **lgb_params)
        ablation.append({"features": "+ " + g if g != "sizing" else "sizing only", "n_features": len(cum),
                         "devtest_roc_auc": roc_auc(y[te], predict(m, X.iloc[te][cum]))})
    for g in ("sizing", "stacks", "position", "line", "board"):
        cols = [c for c in base if c not in groups[g]]
        m = fit_lgbm(X.iloc[sub][cols], y[sub], X.iloc[va][cols], y[va], **lgb_params)
        ablation.append({"features": f"all public minus {g}", "n_features": len(cols),
                         "devtest_roc_auc": roc_auc(y[te], predict(m, X.iloc[te][cols]))})
    results["E5_ablation"] = ablation
    save_json(results, "results.json")

    # ------------------------------------------------------------------ final
    log("final models for the hand-collected test set (trained on HandHQ 1-20 July)")
    grow = 1.1  # a little longer than the early-stopped length: 11% more training data
    for thr in (0.5, 0.6, 0.7):
        yt = labels(d, thr).to_numpy()
        tag = f"thr{int(thr * 100)}"
        final = {
            "base_rate": (BaseRate().fit(X.iloc[trva], yt[trva]), base),
            "bet_size_gto": (BetSizeGTO().fit(X.iloc[trva]), base),
            "bet_size": (BetSizeBinned().fit(X.iloc[trva], yt[trva]), base),
            "logreg": (make_logreg(best_c).fit(X.iloc[trva][base], yt[trva]), base),
            "lightgbm": (fit_lgbm(X.iloc[trva][base], yt[trva], **{**lgb_params, "n_estimators": int(lgb_iters * grow)}), base),
            "lightgbm_pooled": (pooled_fit(pl, pool_w, pool_kind, hq_rows=trva, n_estimators=int(pooled_iters * grow))
                                if thr == 0.5 else None, base),
            "lightgbm_hist": (fit_lgbm(X.iloc[trva][allf], yt[trva], **{**lgb_params, "n_estimators": int(lgb_hist_iters * grow)}), allf),
        }
        if thr != 0.5:  # pooled model needs this threshold's labels
            rows = np.r_[trva, pl]
            w = np.r_[np.ones(len(trva)), np.full(len(pl), pool_w * len(trva) / len(pl))]
            final["lightgbm_pooled"] = (fit_lgbm(X.iloc[rows][base], yt[rows], weight=w,
                                                 **{**hq_params[pool_kind], "n_estimators": int(pooled_iters * grow)}), base)
        if thr == 0.5:
            final["random_forest"] = (make_random_forest(SEED, min_samples_leaf=best_leaf).fit(X.iloc[trva][base], yt[trva]), base)
            final["xgboost"] = (make_xgboost(SEED, n_estimators=int(xgb_iters * grow), early_stopping_rounds=None)
                                .fit(X.iloc[trva][base], yt[trva]), base)
            final["logreg_hist"] = (make_logreg(best_c).fit(X.iloc[trva][allf], yt[trva]), allf)
        for name, (model, cols) in final.items():
            joblib.dump({"model": model, "features": cols, "threshold": thr, "name": name},
                        os.path.join(MODELS, f"{name}_{tag}.joblib"), compress=3)
        log(f"  saved {len(final)} models for threshold {thr}")
    results["final_models"] = {"trained_on": "HandHQ 1-20 July 2009 (+ Pluribus for lightgbm_pooled)",
                               "pooled": {"capacity": pool_kind, "pluribus_weight": pool_w}}
    save_json(results, "results.json")
    log("done")


if __name__ == "__main__":
    main()
