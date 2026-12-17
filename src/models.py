"""Shared model helpers."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from .evaluation import CLASS_NAMES, RANDOM_STATE


def expand_soft_labels(X, y, sample_weight=None):
    """Turn soft labels into weighted rows for classifiers that take one class per row.

    Each segment gets one row per class that received votes, weighted by that
    class's vote share, so every segment's weights add up to 1. Pass the result
    to fit(X_expanded, classes, sample_weight=weights).

    sample_weight: optional weight per segment, multiplied into its rows, so a
    segment's weights add up to its sample_weight instead of 1.

    Expand only after splitting into folds, so a segment's rows stay together.

    Returns X_expanded, classes (class index per row), weights.
    """
    y = np.asarray(y)
    n_segments, n_classes = y.shape

    rows = np.repeat(np.arange(n_segments), n_classes)
    classes = np.tile(np.arange(n_classes), n_segments)
    weights = y.ravel() if sample_weight is None else (y * np.asarray(sample_weight)[:, None]).ravel()

    has_votes = weights > 0
    rows, classes, weights = rows[has_votes], classes[has_votes], weights[has_votes]

    if isinstance(X, pd.DataFrame):
        X_expanded = X.iloc[rows].reset_index(drop=True)
    else:
        X_expanded = np.asarray(X)[rows]
    return X_expanded, classes, weights


class SplineLogisticRegression:
    """Logistic regression on spline features, trained on soft (vote-share) labels.

    Each feature is expanded into smooth curve pieces, so the model can learn
    curved relationships. The defaults were chosen by cross-validated KL.

    fit(X, y): X is preprocessed features, y is (n_segments, 6) vote shares.
    predict_proba(X): (n_segments, 6) probabilities in CLASS_NAMES order.

    In active learning, call fit_spline(X_pool) once before the first round to
    keep the same knots in every round. It uses only features, never labels.
    Never include test features. Without it, fit() refits the knots on the
    data it is given, which is what cross-validation needs.
    """

    def __init__(self, n_knots=5, C=1.0, max_iter=5000):
        """n_knots: knots per feature. C: inverse strength of the L2 penalty."""
        self.n_knots = n_knots
        self.C = C
        self.max_iter = max_iter
        self.spline = None
        self.spline_is_fixed = False

    def _make_spline(self, X):
        """Cubic splines fitted on the features X."""
        # Knots sit at quantiles, and values outside the fitted range are held constant.
        spline = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                   extrapolation="constant")
        return spline.fit(X)

    def fit_spline(self, X_pool):
        """Place the knots once and keep them for all later fits."""
        self.spline = self._make_spline(X_pool)
        self.spline_is_fixed = True
        return self

    def fit(self, X, y, sample_weight=None):
        """Train on vote shares y; sample_weight is one weight per segment."""
        if not self.spline_is_fixed:
            self.spline = self._make_spline(X)
        X_expanded, classes, weights = expand_soft_labels(self.spline.transform(X), y, sample_weight)
        self.model = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.model.fit(X_expanded, classes, sample_weight=weights)
        return self

    def design_matrix(self, X):
        """What the logistic regression sees: the spline features plus a column of ones for the intercept."""
        phi = self.spline.transform(X)
        return np.column_stack([phi, np.ones(len(phi))])

    def predict_proba(self, X):
        """Class probabilities, shape (n_segments, 6)."""
        raw = self.model.predict_proba(self.spline.transform(X))
        # A small labeled set may miss a class, so fill the full 6-class layout.
        proba = np.zeros((len(X), len(CLASS_NAMES)))
        proba[:, self.model.classes_] = raw
        return proba


class SoftLabelXGBoost:
    """XGBoost trained on soft (vote-share) labels.

    The defaults are the settings from Nicolas's search, chosen by
    cross-validated KL.

    fit(X, y): X is the selected features, y is (n_segments, 6) vote shares.
    X needs no scaling or imputation; the settings were tuned on raw features.
    predict_proba(X): (n_segments, 6) probabilities in CLASS_NAMES order.

    Uses xgb.train instead of XGBClassifier, because XGBClassifier raises an
    error when a small labeled set misses a class. Predictions are the same.
    One thread is fastest on small labeled sets; run seeds in parallel instead.
    """

    def __init__(self, n_estimators=700, learning_rate=0.03, max_depth=4, min_child_weight=5,
                 subsample=0.85, colsample_bytree=0.5, reg_lambda=0.1,
                 random_state=RANDOM_STATE, n_jobs=1):
        """Store the settings; the names are those of XGBClassifier."""
        self.n_estimators = n_estimators
        self.params = {
            "objective": "multi:softprob",
            "num_class": len(CLASS_NAMES),
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "seed": random_state,
            "nthread": n_jobs,
        }

    def fit(self, X, y, sample_weight=None):
        """Train on vote shares y; sample_weight is one weight per segment."""
        X_expanded, classes, weights = expand_soft_labels(X, y, sample_weight)
        data = xgb.DMatrix(X_expanded, label=classes, weight=weights, nthread=self.params["nthread"])
        self.model = xgb.train(self.params, data, num_boost_round=self.n_estimators)
        return self

    def predict_proba(self, X):
        """Class probabilities, shape (n_segments, 6)."""
        return self.model.predict(xgb.DMatrix(X, nthread=self.params["nthread"]))


class SoftLabelRandomForest:
    """Random forest trained on soft (vote-share) labels.

    The defaults are the settings from Nathan's search, chosen by
    cross-validated KL.

    fit(X, y): X is preprocessed features, y is (n_segments, 6) vote shares.
    predict_proba(X): (n_segments, 6) probabilities in CLASS_NAMES order.
    """

    def __init__(self, n_estimators=500, min_samples_leaf=5, max_features=0.5,
                 random_state=RANDOM_STATE, n_jobs=-1):
        """Store the settings; the names are those of RandomForestClassifier."""
        self.forest = RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=random_state, n_jobs=n_jobs)

    def fit(self, X, y):
        """Train on vote shares y."""
        X_expanded, classes, weights = expand_soft_labels(X, y)
        self.forest.fit(X_expanded, classes, sample_weight=weights)
        return self

    def predict_proba(self, X):
        """Class probabilities, shape (n_segments, 6)."""
        raw = self.forest.predict_proba(X)
        # A small labeled set may miss a class, so fill the full 6-class layout.
        proba = np.zeros((len(X), len(CLASS_NAMES)))
        proba[:, self.forest.classes_] = raw
        return proba
