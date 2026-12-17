"""Active learning runs for notebooks/development/ALv4.ipynb: paired starts and a record of every segment's votes.

Practice split, spline LR, 20% start (1,109 votes), 10 seeds. The settings are
those of al_runs.py, with two changes:
- Runs with 2 votes per pick start from the first half of the segments that the
  1-vote runs start from (same seed), so the two are paired.
- The number of revealed votes of every segment is saved after every round.

Output, per set of versions (an existing file is never overwritten):
- results/al_v4_<set>_spline_lr.csv: one row per round, as in al_runs.py, plus "version".
- results/al_segments_<set>.npz: one array per run, named "<version>|<seed>", of shape
  (rounds, segments) with the votes revealed so far. Row i belongs to round i of the csv.
  The segments chosen after round i are those where row i + 1 is larger than row i.

Usage, from the project folder:
    caffeinate -i .venv/bin/python scripts/al_v4.py step3   # or step4, step4b, step5, step6
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from al_runs import BUDGET_SHARE, N_EARLY, N_LATE, SEEDS, STARTS, load_practice_split  # noqa: E402
from src.active_learning import run_simulation  # noqa: E402
from src.models import SplineLogisticRegression  # noqa: E402

START_VOTES = STARTS["20%"]
OOS_FOLDS = 5
COUNT = {"segment_weight": "count"}  # every vote counts the same; adopted after step 4

# version: (strategy, allow_revote, votes per pick, out-of-sample scores for labeled segments[, training_labels options])
SETS = {
    "step3": {
        "hard: random, revotes": ("random", True, 1, False),
        "hard: entropy, revotes": ("entropy", True, 1, True),
        "hard: entropy, new only": ("entropy", False, 1, False),
        "hard: lmu": ("lmu", True, 1, True),
        "soft2: random, new only": ("random", False, 2, False),
        "soft2: random, revotes": ("random", True, 2, False),
        "soft2: entropy, new only": ("entropy", False, 2, False),
        "soft2: least confidence, new only": ("least_confidence", False, 2, False),
        "soft2: lmu": ("lmu", True, 2, True),
    },
    # Segments weighted by their number of votes; compared with the unweighted runs of step 3
    "step4": {
        f"hard: {name}, {weight}": (strategy, True, 1, oos, {"segment_weight": weight})
        for weight in ("count", "sqrt")
        for name, strategy, oos in (("random, revotes", "random", False), ("lmu", "lmu", True))
    },
    # The remaining versions that weighting can change, for the learning curves on the weighted scale
    "step4b": {
        "hard: entropy, revotes, count": ("entropy", True, 1, True, {"segment_weight": "count"}),
        "soft2: lmu, count": ("lmu", True, 2, True, {"segment_weight": "count"}),
    },
    # BADGE. Weighting changes nothing for the new-only versions, so they compare directly with step 3
    "step5": {
        "hard: badge, new only": ("badge", False, 1, False, COUNT),
        "soft2: badge, new only": ("badge", False, 2, False, COUNT),
        "hard: badge_lmu, count": ("badge_lmu", True, 1, True, COUNT),
    },
    # 2 votes per pick for entropy with revotes; compared with the 1-vote runs of step 4b
    "step6": {
        "soft2: entropy, revotes, count": ("entropy", True, 2, True, COUNT),
    },
}


def one_run(data, version, settings, seed, budget=None):
    """One simulation. Returns its learning curve and the votes per segment after every round."""
    strategy, allow_revote, votes_per_pick, oos, *rest = settings
    label_options = rest[0] if rest else None
    X_pool, X_eval, X_test = data["spline_lr"]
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
        lambda s: SplineLogisticRegression().fit_spline(X_pool), X_pool, votes, X_eval, data["y_eval"],
        strategy, allow_revote, seed, start_size=START_VOTES // votes_per_pick, start_draw=START_VOTES,
        N=N_EARLY // votes_per_pick, N_late=N_LATE // votes_per_pick,
        budget=budget or int(votes.sum() * BUDGET_SHARE), votes_per_segment=votes_per_pick, start_votes=votes_per_pick,
        X_test=X_test, y_test=data["y_test"], oos_folds=OOS_FOLDS if oos else None, groups=data["groups"],
        on_pick=on_pick, label_options=label_options)
    revealed = np.stack(revealed)
    assert (revealed.sum(axis=1) == curve["votes_used"]).all()  # the record matches the simulation in every round
    return curve.assign(version=version, votes_per_pick=votes_per_pick, start="20%"), revealed


def main(set_name):
    """Run one set of versions for all seeds and save the curves and votes per segment."""
    out_csv = PROJECT_DIR / "results" / f"al_v4_{set_name}_spline_lr.csv"
    out_npz = PROJECT_DIR / "results" / f"al_segments_{set_name}.npz"
    for path in (out_csv, out_npz):
        if path.exists():
            sys.exit(f"{path} already exists; move it away first.")
    data = load_practice_split()
    # Longest runs (revotes) first, so the cores stay busy until the end
    versions = sorted(SETS[set_name].items(), key=lambda item: not item[1][1])
    jobs = [(version, settings, seed) for version, settings in versions for seed in SEEDS]

    def job(version, settings, seed):
        """One run, labeled with its version and seed."""
        return version, seed, *one_run(data, version, settings, seed)

    started, curves, records = time.time(), [], {}
    for version, seed, curve, revealed in Parallel(n_jobs=-1, return_as="generator_unordered")(
            delayed(job)(*j) for j in jobs):
        curves.append(curve)
        records[f"{version}|{seed}"] = revealed
        print(f"{len(curves)}/{len(jobs)} runs, {(time.time() - started) / 60:.1f} min", flush=True)
    pd.concat(curves, ignore_index=True).sort_values(["version", "seed", "round"]).to_csv(out_csv, index=False)
    np.savez_compressed(out_npz, **records)
    print("saved", out_csv, "and", out_npz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("set_name", choices=list(SETS))
    main(parser.parse_args().set_name)
