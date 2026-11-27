"""The models compared in the project, all behind one fit / predict_proba interface.

Baselines
  base_rate     predicts the training bluff rate for every bet
  bet_size      bet-to-pot ratio only: bluff rate learned per bet-size bin
  bet_size_gto  bet-to-pot ratio only, no training: the game-theory bluff
                share for that size, s / (1 + 2s)
Learned on all features
  logreg, random_forest, lightgbm, xgboost
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class BaseRate(BaseEstimator, ClassifierMixin):
    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.average(y, weights=sample_weight))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])


class BetSizeBinned(BaseEstimator, ClassifierMixin):
    """Bluff rate per bet-to-pot bin (equal-count bins fitted on training data)."""

    def __init__(self, bins: int = 20, column: str = "bet_to_pot", min_weight: float = 50.0):
        self.bins = bins
        self.column = column
        self.min_weight = min_weight

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.array([0, 1])
        x = np.asarray(X[self.column], float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)[1:-1]))
        which = np.searchsorted(edges, x, side="right")
        overall = np.average(y, weights=w)
        self.edges_ = edges
        self.rates_ = np.full(len(edges) + 1, overall)
        for b in range(len(edges) + 1):
            m = which == b
            if w[m].sum() >= self.min_weight:
                self.rates_[b] = np.average(y[m], weights=w[m])
        return self

    def predict_proba(self, X):
        p = self.rates_[np.searchsorted(self.edges_, np.asarray(X[self.column], float), side="right")]
        return np.column_stack([1 - p, p])


class BetSizeGTO(BaseEstimator, ClassifierMixin):
    """Rule of thumb with no training: a balanced bettor who bets s times the pot
    bluffs s / (1 + 2s) of the time (exactly the caller's pot odds)."""

    def __init__(self, column: str = "bet_to_pot"):
        self.column = column

    def fit(self, X, y=None, sample_weight=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = np.clip(np.asarray(X[self.column], float), 0, None)
        p = s / (1 + 2 * s)
        return np.column_stack([1 - p, p])


def make_logreg(C: float = 1.0):
    # Heavy-tailed ratio features (bet/pot, SPR, ...) are clipped by the scaler's
    # companion step below; missing values get the median plus a "was missing" flag.
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        _Clip(),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=300),
    )


class _Clip(BaseEstimator):
    """Clip each column to its 0.5th-99.5th training percentile."""

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.percentile(X, [0.5, 99.5], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


def make_random_forest(seed: int = 0, n_estimators: int = 300, min_samples_leaf: int = 25,
                       max_samples: float | int | None = 200_000):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features="sqrt",
            max_samples=max_samples, n_jobs=-1, random_state=seed),
    )


def make_lightgbm(seed: int = 0, **params):
    import lightgbm as lgb

    defaults = dict(
        objective="binary", n_estimators=2000, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)
    defaults.update(params)
    return lgb.LGBMClassifier(**defaults)


def make_xgboost(seed: int = 0, **params):
    import xgboost as xgb

    defaults = dict(
        n_estimators=2000, learning_rate=0.05, max_depth=7, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
        eval_metric="logloss", random_state=seed, n_jobs=-1, early_stopping_rounds=50)
    defaults.update(params)
    return xgb.XGBClassifier(**defaults)


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
