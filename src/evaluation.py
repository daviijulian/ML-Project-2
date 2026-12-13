"""Shared evaluation setup, so every model is compared on equal terms.

Everyone should use these metrics and these cross-validation folds.
"""
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42
N_SPLITS = 5
CLASS_NAMES = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]


def segment_kl(y_true, y_pred, eps=1e-7):
    """KL(true || predicted) of every segment."""
    y_pred = np.clip(y_pred, eps, 1)
    y_pred = y_pred / y_pred.sum(axis=1, keepdims=True)
    return rel_entr(y_true, y_pred).sum(axis=1)


def kl_divergence(y_true, y_pred, eps=1e-7):
    """Mean KL(true || predicted) over segments. Lower is better, 0 is perfect."""
    return segment_kl(y_true, y_pred, eps).mean()


def majority_class(y):
    """Index of the class with the most votes (ties go to the first class, like expert_consensus)."""
    return np.asarray(y).argmax(axis=1)


def macro_f1(y_true, y_pred):
    """Macro-F1 of the predicted top class against the majority vote. Higher is better."""
    return f1_score(majority_class(y_true), majority_class(y_pred),
                    labels=range(len(CLASS_NAMES)), average="macro", zero_division=0)


def evaluate(y_true, y_pred):
    """Both project metrics for one set of predictions."""
    return {"kl": kl_divergence(y_true, y_pred), "macro_f1": macro_f1(y_true, y_pred)}


def get_cv_folds(y, groups):
    """The shared 5 folds: each patient in one fold only, class balance kept similar across folds."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return list(cv.split(np.zeros(len(y)), majority_class(y), groups))


def cross_validate(fit_predict, X, y, folds):
    """Score a model on the shared folds.

    fit_predict(X_fit, y_fit, X_val) must train on the first two and return
    predicted class probabilities for X_val, with columns in CLASS_NAMES order.
    """
    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        y_pred = fit_predict(X.iloc[train_idx], y[train_idx], X.iloc[val_idx])
        rows.append({"fold": fold, **evaluate(y[val_idx], y_pred)})
    return pd.DataFrame(rows)


# Active learning: performance on a 0-100% scale, and scores for a whole learning curve

def prior_prediction(y_pool):
    """The mean soft label of the pool: what a model would predict without looking at the features."""
    return np.asarray(y_pool).mean(axis=0)


def normalized_performance(kl, kl_prior, kl_ceiling):
    """KL as a share of the possible gain: 0 = the prior prediction, 1 = the model trained on all votes."""
    return (kl_prior - kl) / (kl_prior - kl_ceiling)


def kl_target(level, kl_prior, kl_ceiling):
    """The KL at which normalized_performance equals level (e.g. 0.95)."""
    return kl_ceiling + (1 - level) * (kl_prior - kl_ceiling)


def votes_to_reach(votes_used, kl, target):
    """First number of votes at which one run's KL is at or below target, interpolated between rounds.

    Infinite if the run never gets there, so medians over seeds stay honest.
    """
    votes_used, kl = np.asarray(votes_used, dtype=float), np.asarray(kl, dtype=float)
    reached = np.flatnonzero(kl <= target)
    if len(reached) == 0:
        return np.inf
    i = reached[0]
    if i == 0:
        return votes_used[0]
    return votes_used[i - 1] + (kl[i - 1] - target) / (kl[i - 1] - kl[i]) * (votes_used[i] - votes_used[i - 1])


def area_under_curve(votes_used, performance, first, last, n_points=200):
    """Mean performance of one run between two vote counts, interpolated between rounds.

    NaN if the run does not cover the whole range; its last value is never extended.
    """
    votes_used = np.asarray(votes_used)
    if votes_used[0] > first or votes_used[-1] < last:
        return np.nan
    return np.interp(np.linspace(first, last, n_points), votes_used, performance).mean()
