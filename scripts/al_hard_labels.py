"""Main hard-label active learning runs on the practice split (see notebooks/ALv2.ipynb).

Every pick reveals one vote. Runs every strategy, with and without revotes,
from a 20% and a 5% start, for 10 seeds, and scores every round on the
evaluation set and the real test set. Results go to
results/al_hard_labels_<model>.csv, so the figures can be redrawn without rerunning.

Usage, from the project folder:
    .venv/bin/python scripts/al_hard_labels.py spline_lr
    .venv/bin/python scripts/al_hard_labels.py xgboost
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src import VOTE_COLS, load_data  # noqa: E402
from src.active_learning import STRATEGIES, run_simulation  # noqa: E402
from src.evaluation import get_cv_folds  # noqa: E402
from src.models import SoftLabelXGBoost, SplineLogisticRegression  # noqa: E402
from src.preprocessing import Preprocessor, get_feature_cols, get_soft_labels, load_selected_features  # noqa: E402

MIN_EVAL_VOTES = 10       # like the real test set
SEEDS = range(10)
N_EARLY = 279             # 5% of all data per round (the pool is 80% of it)
N_LATE = 600              # votes per round once votes used reach the pool size (revote runs only)
BUDGET_SHARE = 0.5        # revote runs stop at half of the pool's votes; new-only runs stop at one vote per segment
STARTS = {"20%": 1109, "5%": 279}


def load_practice_split():
    """The ALv2 setup: pool = fold 0 training part, evaluation = fold 0 held-out segments with >= 10 votes."""
    import os
    os.chdir(PROJECT_DIR)
    train, test = load_data()
    train = train.reset_index(drop=True)
    feature_cols = get_feature_cols(train)
    pool_idx, held_out_idx = get_cv_folds(get_soft_labels(train), train["patient_id"].to_numpy())[0]
    eval_idx = held_out_idx[train.loc[held_out_idx, "num_votes"].to_numpy() >= MIN_EVAL_VOTES]

    selected = load_selected_features()
    preprocessor = Preprocessor().fit(train.loc[pool_idx, feature_cols])
    data = {
        "votes": train.loc[pool_idx, VOTE_COLS].to_numpy(),
        "y_eval": get_soft_labels(train)[eval_idx],
        "y_test": get_soft_labels(test),
        # Preprocessed features for spline LR
        "spline_lr": tuple(preprocessor.transform(df[feature_cols])[selected].reset_index(drop=True)
                           for df in (train.loc[pool_idx], train.loc[eval_idx], test)),
        # Raw features for XGBoost, which was tuned without preprocessing
        "xgboost": tuple(df[selected].reset_index(drop=True) for df in (train.loc[pool_idx], train.loc[eval_idx], test)),
    }
    assert len(data["votes"]) == 4457 and len(eval_idx) == 991
    return data


def main(model_name):
    data = load_practice_split()
    X_pool, X_eval, X_test = data[model_name]
    if model_name == "spline_lr":
        make_model = lambda seed: SplineLogisticRegression().fit_spline(X_pool)  # noqa: E731
    else:
        make_model = lambda seed: SoftLabelXGBoost(random_state=seed)  # noqa: E731
    budget = int(data["votes"].sum() * BUDGET_SHARE)

    def one_run(strategy, allow_revote, start, seed):
        result = run_simulation(make_model, X_pool, data["votes"], X_eval, data["y_eval"], strategy, allow_revote,
                                seed, start_size=STARTS[start], N=N_EARLY, N_late=N_LATE, budget=budget,
                                X_test=X_test, y_test=data["y_test"])
        return result.assign(model=model_name, start=start)

    # Longest runs (revotes) first, so the cores stay busy until the end
    jobs = [(s, r, start, seed) for r in (True, False) for s in STRATEGIES for start in STARTS for seed in SEEDS]
    out = PROJECT_DIR / "results" / f"al_hard_labels_{model_name}.csv"
    started, results = time.time(), []
    for result in Parallel(n_jobs=-1, return_as="generator_unordered")(delayed(one_run)(*job) for job in jobs):
        results.append(result)
        print(f"{len(results)}/{len(jobs)} runs, {(time.time() - started) / 60:.1f} min", flush=True)
        if len(results) % 10 == 0 or len(results) == len(jobs):
            pd.concat(results, ignore_index=True).to_csv(out, index=False)  # partial saves, in case it stops
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
