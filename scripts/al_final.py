"""Final active learning runs: all of train_pool as the pool, scored on the test set.

The settings were chosen on the practice split (notebooks/development/ALv2 to ALv4) and are
frozen here; nothing is tuned on these results. Sizes are those of the practice
split times 5,569 / 4,457, so a round is the same share of the pool:
- start: 1,386 votes; rounds of 348 votes, then 750 once the votes used reach
  the number of segments; runs with revotes stop at half of the pool's votes.
- Training gives every vote the same weight (segments weighted by their number of votes).
- Runs with 2 votes per pick start from the first half of the segments of the 1-vote runs.

Output (existing files are never overwritten):
- results/al_final_<model>.csv: one row per round; kl and macro_f1 are on the test set.
- results/al_final_<model>_reference.csv: test KL of the average label (0%) and of
  the model trained on all votes (100%), with and without weighting.
- results/al_final_<model>_segments.npz: votes per segment after every round.

Usage, from the project folder:
    caffeinate -i .venv/bin/python scripts/al_final.py spline_lr
    caffeinate -i .venv/bin/python scripts/al_final.py xgboost   # 6 of the 9 versions
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src import VOTE_COLS, load_data  # noqa: E402
from src.active_learning import fit_on_votes, run_simulation  # noqa: E402
from src.evaluation import evaluate, prior_prediction  # noqa: E402
from src.models import SoftLabelXGBoost, SplineLogisticRegression  # noqa: E402
from src.preprocessing import Preprocessor, get_feature_cols, get_soft_labels, load_selected_features  # noqa: E402

START_VOTES, VOTES_EARLY, VOTES_LATE = 1386, 348, 750
BUDGET_SHARE = 0.5
OOS_FOLDS = 5

# version: (strategy, allow_revote, votes per pick, out-of-sample scores for labeled segments, segment weight)
VERSIONS = {
    "1 vote: random, new only": ("random", False, 1, False, "count"),
    "1 vote: entropy, new only": ("entropy", False, 1, False, "count"),
    "1 vote: random, revotes": ("random", True, 1, False, "count"),
    "1 vote: entropy, revotes": ("entropy", True, 1, True, "count"),
    "1 vote: entropy, revotes, no weighting": ("entropy", True, 1, True, "none"),
    "1 vote: lmu": ("lmu", True, 1, True, "count"),
    "2 votes: random, new only": ("random", False, 2, False, "count"),
    "2 votes: entropy, new only": ("entropy", False, 2, False, "count"),
    "2 votes: lmu": ("lmu", True, 2, True, "count"),
}
PLAN = {"spline_lr": (list(VERSIONS), range(10)),
        "xgboost": (["1 vote: random, new only", "1 vote: entropy, new only", "1 vote: random, revotes",
                     "1 vote: entropy, revotes", "1 vote: lmu", "2 votes: entropy, new only"], range(10))}


def load_final_split():
    """Pool = train_pool, scored on the test set. Preprocessing is fitted on the pool only."""
    os.chdir(PROJECT_DIR)
    train, test = load_data()
    train = train.reset_index(drop=True)
    feature_cols, selected = get_feature_cols(train), load_selected_features()
    preprocessor = Preprocessor().fit(train[feature_cols])
    assert len(train) == 5569 and len(test) == 1155 and not set(train["patient_id"]) & set(test["patient_id"])
    return {"votes": train[VOTE_COLS].to_numpy(), "groups": train["patient_id"].to_numpy(), "y_test": get_soft_labels(test),
            "spline_lr": tuple(preprocessor.transform(df[feature_cols])[selected].reset_index(drop=True) for df in (train, test)),
            "xgboost": tuple(df[selected].reset_index(drop=True) for df in (train, test))}


def model_maker(model_name, X_pool):
    """A function seed -> new model. Spline LR places its knots once, on the features of the whole pool."""
    if model_name == "spline_lr":
        return lambda seed: SplineLogisticRegression().fit_spline(X_pool)
    return lambda seed: SoftLabelXGBoost(random_state=seed)


def one_run(data, model_name, version, seed, budget=None):
    """Run one version with one seed. Returns the learning curve and the votes per segment after every round."""
    strategy, allow_revote, votes_per_pick, oos, weight = VERSIONS[version]
    X_pool, X_test = data[model_name]
    votes = data["votes"]
    n_votes = votes.sum(axis=1)
    revealed = []

    def on_pick(round_, model, pool, chosen):
        """Record the votes per segment before the first pick and after every pick."""
        if not revealed:
            revealed.append(pool.n_revealed.astype(np.uint8))
        after = pool.n_revealed.copy()
        after[chosen] = np.minimum(after[chosen] + votes_per_pick, n_votes[chosen])
        revealed.append(after.astype(np.uint8))

    curve = run_simulation(
        model_maker(model_name, X_pool), X_pool, votes, X_test, data["y_test"], strategy, allow_revote, seed,
        start_size=START_VOTES // votes_per_pick, start_draw=START_VOTES, N=VOTES_EARLY // votes_per_pick,
        N_late=VOTES_LATE // votes_per_pick, budget=budget or int(votes.sum() * BUDGET_SHARE),
        votes_per_segment=votes_per_pick, start_votes=votes_per_pick, oos_folds=OOS_FOLDS if oos else None,
        groups=data["groups"], on_pick=on_pick, label_options={"segment_weight": weight})
    revealed = np.stack(revealed)
    assert (revealed.sum(axis=1) == curve["votes_used"]).all()
    return curve.assign(version=version, model=model_name, votes_per_pick=votes_per_pick), revealed


def reference(data, model_name):
    """The 0% and 100% points of the performance scale, on the test set."""
    X_pool, X_test = data[model_name]
    votes, y_test = data["votes"], data["y_test"]
    prior = prior_prediction(votes / votes.sum(axis=1, keepdims=True))
    rows = [{"reference": "average label", **evaluate(y_test, np.tile(prior, (len(y_test), 1)))}]
    for weight in ("none", "count"):
        model = fit_on_votes(model_maker(model_name, X_pool)(0), X_pool, votes, segment_weight=weight)
        rows.append({"reference": f"all votes, {weight}", **evaluate(y_test, model.predict_proba(X_test))})
    return pd.DataFrame(rows)


def main(model_name):
    """Run all versions and seeds of one model in parallel and save the three result files."""
    base = PROJECT_DIR / "results" / f"al_final_{model_name}"
    outputs = [Path(f"{base}{end}") for end in (".csv", "_reference.csv", "_segments.npz")]
    for path in outputs:
        if path.exists():
            sys.exit(f"{path} already exists; move it away first.")
    data = load_final_split()
    versions, seeds = PLAN[model_name]
    versions = sorted(versions, key=lambda v: (not VERSIONS[v][1], not VERSIONS[v][3]))  # longest runs first
    jobs = [(version, seed) for seed in seeds for version in versions] if model_name == "xgboost" else \
        [(version, seed) for version in versions for seed in seeds]

    def job(version, seed):
        """One run, labeled with its version and seed."""
        return version, seed, *one_run(data, model_name, version, seed)

    started, curves, records = time.time(), [], {}
    partial = Path(f"{base}_partial.csv")
    for version, seed, curve, revealed in Parallel(n_jobs=-1, return_as="generator_unordered")(delayed(job)(*j) for j in jobs):
        curves.append(curve)
        records[f"{version}|{seed}"] = revealed
        pd.concat(curves, ignore_index=True).to_csv(partial, index=False)  # in case it stops
        print(f"{len(curves)}/{len(jobs)} runs, {(time.time() - started) / 60:.1f} min ({version}, seed {seed})", flush=True)
    pd.concat(curves, ignore_index=True).sort_values(["version", "seed", "round"]).to_csv(outputs[0], index=False)
    reference(data, model_name).to_csv(outputs[1], index=False)
    np.savez_compressed(outputs[2], **records)
    partial.unlink()
    print("saved", *outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(PLAN))
    main(parser.parse_args().model)
