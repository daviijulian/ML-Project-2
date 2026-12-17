"""One vote on 1,109 segments or two votes on 554 of them? Compares the two starts over 200 random draws.

The active learning runs have only 10 seeds, too few to measure the difference
between the two starting sets. Here only the first model is trained (no active
learning), so many more draws are cheap. Output: results/start_check.csv.

Usage, from the project folder:
    .venv/bin/python scripts/start_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from al_runs import load_practice_split  # noqa: E402
from src.active_learning import VotePool  # noqa: E402
from src.evaluation import evaluate  # noqa: E402
from src.models import SplineLogisticRegression  # noqa: E402

DRAWS = range(1000, 1200)  # not the seeds of the active learning runs


def one_draw(data, seed):
    """Train the first model on one random draw, with 1 and with 2 votes per segment."""
    X_pool, X_eval, X_test = data["spline_lr"]
    segments = np.random.default_rng([seed, 1]).choice(len(X_pool), 1109, replace=False)
    rows = []
    for votes_per_segment in (1, 2):
        pool = VotePool(data["votes"], seed)
        pool.reveal(segments[:1109 // votes_per_segment], votes_per_segment)
        labeled, shares = pool.soft_labels()
        model = SplineLogisticRegression().fit_spline(X_pool).fit(X_pool.iloc[labeled], shares)
        rows.append({"seed": seed, "votes_per_segment": votes_per_segment, "votes_used": pool.votes_used,
                     "kl": evaluate(data["y_eval"], model.predict_proba(X_eval))["kl"],
                     "test_kl": evaluate(data["y_test"], model.predict_proba(X_test))["kl"]})
    return rows


if __name__ == "__main__":
    data = load_practice_split()
    rows = Parallel(n_jobs=-1)(delayed(one_draw)(data, seed) for seed in DRAWS)
    pd.DataFrame(sum(rows, [])).to_csv(PROJECT_DIR / "results" / "start_check.csv", index=False)
    print("saved results/start_check.csv")
