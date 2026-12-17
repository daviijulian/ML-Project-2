"""Quick check of label weighting and smoothing, before any active learning run (notebooks/development/ALv4.ipynb, step 4).

Only the training step changes; the segments and votes are fixed:
- full pool:  every vote of every segment (once; about 13 votes per segment).
- single vote: one random vote on 1,109 or on all 4,457 segments (10 seeds).
- from runs:  the votes revealed by random revotes and lmu (step 3) at about
  4,457, 8,914 and 15,000 votes (10 seeds), where segments have 1 to a few votes.

Output: results/weighting_check.csv. Choices use the evaluation set only.

Usage, from the project folder:
    .venv/bin/python scripts/weighting_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from al_runs import SEEDS, load_practice_split  # noqa: E402
from src.active_learning import VotePool, fit_on_votes  # noqa: E402
from src.evaluation import evaluate  # noqa: E402
from src.models import SplineLogisticRegression  # noqa: E402

VARIANTS = {"none": {}, "count": {"segment_weight": "count"}, "sqrt": {"segment_weight": "sqrt"},
            **{f"smooth {a}": {"smooth_alpha": a} for a in (0.5, 1, 2, 4)}}


def reveal(votes, seed, n_per_segment):
    """The first n votes of every segment, in the order of the active learning runs with this seed."""
    pool = VotePool(votes, seed)
    for k in range(1, n_per_segment.max() + 1):
        pool.reveal(np.flatnonzero(n_per_segment >= k), 1)
    return pool.revealed_counts


def score(data, test_case, seed, counts):
    """KL on the evaluation and test sets for one labeled set, for every weighting and smoothing option."""
    X_pool, X_eval, X_test = data["spline_lr"]
    labeled = np.flatnonzero(counts.sum(axis=1))
    rows = []
    for variant, options in VARIANTS.items():
        model = fit_on_votes(SplineLogisticRegression().fit_spline(X_pool), X_pool.iloc[labeled], counts[labeled], **options)
        rows.append({"case": test_case, "seed": seed, "variant": variant, "segments": len(labeled), "votes": int(counts.sum()),
                     "kl": evaluate(data["y_eval"], model.predict_proba(X_eval))["kl"],
                     "test_kl": evaluate(data["y_test"], model.predict_proba(X_test))["kl"]})
    return rows


if __name__ == "__main__":
    data = load_practice_split()
    votes = data["votes"]
    cases = [("full pool", 0, votes)]
    with np.load(PROJECT_DIR / "results" / "al_segments_step3.npz") as records:
        for seed in SEEDS:
            start = (records[f"hard: entropy, new only|{seed}"][0] > 0).astype(int)
            cases.append(("single vote, 1,109 segments", seed, reveal(votes, seed, start)))
            cases.append(("single vote, 4,457 segments", seed, reveal(votes, seed, np.ones(len(votes), dtype=int))))
            for version in ("random, revotes", "lmu"):
                record = records[f"hard: {version}|{seed}"].astype(int)
                for v in (4457, 8914, 15000):
                    state = record[record.sum(axis=1) <= v][-1]
                    cases.append((f"{version}, {v:,} votes", seed, reveal(votes, seed, state)))
    rows = Parallel(n_jobs=-1)(delayed(score)(data, *case) for case in cases)
    pd.DataFrame(sum(rows, [])).to_csv(PROJECT_DIR / "results" / "weighting_check.csv", index=False)
    print("saved results/weighting_check.csv")
