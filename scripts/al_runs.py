"""Main active learning runs on the practice split (see notebooks/development/ALv2.ipynb and ALv3.ipynb).

Every pick reveals one vote (hard labels) or a few votes (soft labels). Runs
every strategy, with and without revotes, from a 20% and a 5% start, for 10
seeds, and scores every round on the evaluation set and the real test set.

Rounds always add the same number of votes (279, then 600), so with 2 or 3
votes per pick a round chooses 2 or 3 times fewer segments. The start segments
get the same number of votes per segment as later picks. With --start-in-votes,
the start sizes count votes instead of segments (20% = 1,109 votes, so 554
segments with 2 votes each), so every version starts from the same budget.

Results go to results/al_hard_labels_<model>.csv (1 vote per pick) or
results/al_soft<k>_labels_<model>.csv (k votes per pick), so the figures can be
redrawn without rerunning.

Usage, from the project folder:
    .venv/bin/python scripts/al_runs.py spline_lr        # 1 vote per pick
    .venv/bin/python scripts/al_runs.py xgboost
    .venv/bin/python scripts/al_runs.py spline_lr 2      # 2 votes per pick
    .venv/bin/python scripts/al_runs.py spline_lr --oos 5  # out-of-sample scores, 5 folds
    .venv/bin/python scripts/al_runs.py spline_lr --oos 5 --strategies lmu hybrid_0.3 sequential --tag _step2
    .venv/bin/python scripts/al_runs.py spline_lr 2 --start-in-votes --tag _vstart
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
N_EARLY = 279             # votes per round: 5% of all data (the pool is 80% of it)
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
        "groups": train.loc[pool_idx, "patient_id"].to_numpy(),  # patient IDs, for out-of-sample folds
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


def main(model_name, votes_per_pick=1, oos_folds=None, strategies=None, tag="", start_in_votes=False):
    """Run every strategy, start size and seed in parallel and save the learning curves."""
    data = load_practice_split()
    X_pool, X_eval, X_test = data[model_name]
    if model_name == "spline_lr":
        make_model = lambda seed: SplineLogisticRegression().fit_spline(X_pool)  # noqa: E731
    else:
        make_model = lambda seed: SoftLabelXGBoost(random_state=seed)  # noqa: E731
    budget = int(data["votes"].sum() * BUDGET_SHARE)

    def one_run(strategy, allow_revote, start, seed):
        """One simulation run, labeled with its settings."""
        # N counts segments, so divide the votes per round by the votes per pick
        start_size = STARTS[start] // votes_per_pick if start_in_votes else STARTS[start]
        result = run_simulation(make_model, X_pool, data["votes"], X_eval, data["y_eval"], strategy, allow_revote,
                                seed, start_size=start_size, N=N_EARLY // votes_per_pick,
                                N_late=N_LATE // votes_per_pick, budget=budget,
                                votes_per_segment=votes_per_pick, start_votes=votes_per_pick,
                                X_test=X_test, y_test=data["y_test"], oos_folds=oos_folds, groups=data["groups"])
        return result.assign(model=model_name, start=start, votes_per_pick=votes_per_pick, oos_folds=oos_folds or 0)

    # Longest runs (revotes) first, so the cores stay busy until the end
    jobs = [(s, r, start, seed) for r in (True, False) for s in STRATEGIES for start in STARTS for seed in SEEDS]
    if strategies:
        # Chosen strategies, with revotes only (the step 2 strategies decide themselves when to relabel)
        jobs = [(s, True, start, seed) for s in strategies for start in STARTS for seed in SEEDS]
    elif oos_folds:
        # Out-of-sample scoring only matters for model-based strategies with revotes
        jobs = [job for job in jobs if job[1] and job[0] != "random"]
    label_name = "hard" if votes_per_pick == 1 else f"soft{votes_per_pick}"
    suffix = f"_oos{oos_folds}" if oos_folds else ""
    out = PROJECT_DIR / "results" / f"al_{label_name}_labels{suffix}{tag}_{model_name}.csv"
    started, results = time.time(), []
    for result in Parallel(n_jobs=-1, return_as="generator_unordered")(delayed(one_run)(*job) for job in jobs):
        results.append(result)
        print(f"{len(results)}/{len(jobs)} runs, {(time.time() - started) / 60:.1f} min", flush=True)
        if len(results) % 10 == 0 or len(results) == len(jobs):
            pd.concat(results, ignore_index=True).to_csv(out, index=False)  # partial saves, in case it stops
    print("saved", out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["spline_lr", "xgboost"])
    parser.add_argument("votes_per_pick", nargs="?", type=int, default=1)
    parser.add_argument("--oos", type=int, default=None, metavar="FOLDS",
                        help="score labeled candidates out of sample with this many folds (revote runs of "
                             "entropy and least confidence only)")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="run only these strategies, with revotes (e.g. lmu hybrid_0.3 sequential)")
    parser.add_argument("--tag", default="", help="added to the output file name, e.g. _step2")
    parser.add_argument("--start-in-votes", action="store_true",
                        help="start sizes count votes, not segments (same start budget for every votes_per_pick)")
    args = parser.parse_args()
    main(args.model, args.votes_per_pick, args.oos, args.strategies, args.tag, args.start_in_votes)
