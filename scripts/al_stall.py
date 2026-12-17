"""Why do entropy revotes stall? Splits the uncertainty of every pick in two (see notebooks/development/ALv3.ipynb, step 4).

Reruns entropy and random revotes (spline LR, 20% start, 3 seeds) on the
practice split and, for every chosen segment, records:
- aleatoric: entropy of the segment's full vote distribution (all its votes,
  hidden ones included), scaled to 0-1. How much the experts disagree; more
  votes do not make it smaller. Only measurable because this is a simulation.
- epistemic: disagreement between 5 bootstrap copies of the model trained on
  the votes revealed so far (mutual information, as in BALD), scaled to 0-1.
  How unsure the model is because it has not seen enough data.
- total: entropy of the mean bootstrap prediction (= expected entropy + epistemic).
- model_entropy: entropy of the run's own model, the score entropy ranks by.
- prior_votes: votes the segment already had when it was chosen.

The runs are the same as in results/al_hard_labels_spline_lr.csv (same seeds,
round sizes and strategies), only stopped at 13,371 votes (3 votes per segment
on average), where the stall is clear.

Usage, from the project folder:
    .venv/bin/python scripts/al_stall.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from al_runs import N_EARLY, N_LATE, STARTS, load_practice_split  # noqa: E402
from src.active_learning import run_simulation  # noqa: E402
from src.models import SplineLogisticRegression  # noqa: E402

STRATEGIES = ["entropy", "random"]
SEEDS = range(3)
START = "20%"
N_BOOTSTRAP = 5
BUDGET = 3 * 4457  # 13,371 votes


def entropy(p):
    """Entropy of each row, scaled to 0-1 by dividing by log(K)."""
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])


def one_run(strategy, seed, data):
    """Rerun one strategy and seed, and record the uncertainty of every pick."""
    X_pool, X_eval, _ = data["spline_lr"]
    votes = data["votes"]
    true_shares = votes / votes.sum(axis=1, keepdims=True)
    make_model = lambda s: SplineLogisticRegression().fit_spline(X_pool)  # noqa: E731
    boot_rng = np.random.default_rng([seed, 5])  # separate, so the run itself is unchanged
    picks = []

    def on_pick(round_, model, pool, chosen):
        """Split the uncertainty of this round's picks with bootstrap models."""
        segments, shares = pool.soft_labels()
        X_chosen = X_pool.iloc[chosen]
        boot = []
        for _ in range(N_BOOTSTRAP):
            rows = boot_rng.integers(0, len(segments), len(segments))
            boot_model = make_model(seed).fit(X_pool.iloc[segments[rows]], shares[rows])
            boot.append(boot_model.predict_proba(X_chosen))
        boot = np.stack(boot)                     # (bootstrap, chosen, class)
        total = entropy(boot.mean(axis=0))
        expected = np.mean([entropy(b) for b in boot], axis=0)
        picks.append(pd.DataFrame({
            "round": round_, "votes_used": pool.votes_used, "segment": chosen,
            "prior_votes": pool.n_revealed[chosen],
            "aleatoric": entropy(true_shares[chosen]),
            "epistemic": total - expected, "total": total,
            "model_entropy": entropy(model.predict_proba(X_chosen)),
        }))

    curve = run_simulation(make_model, X_pool, votes, X_eval, data["y_eval"], strategy, True, seed,
                           start_size=STARTS[START], N=N_EARLY, N_late=N_LATE, budget=BUDGET, on_pick=on_pick)
    return (curve.assign(start=START),
            pd.concat(picks, ignore_index=True).assign(strategy=strategy, seed=seed, start=START))


def main():
    """Run both strategies for all seeds and save the curves and the picks."""
    data = load_practice_split()
    started = time.time()
    jobs = [(s, seed) for s in STRATEGIES for seed in SEEDS]
    out = Parallel(n_jobs=-1)(delayed(one_run)(s, seed, data) for s, seed in jobs)
    curves = pd.concat([c for c, _ in out], ignore_index=True)
    picks = pd.concat([p for _, p in out], ignore_index=True)
    curves.to_csv(PROJECT_DIR / "results" / "al_stall_runs_spline_lr.csv", index=False)
    picks.to_csv(PROJECT_DIR / "results" / "al_stall_picks_spline_lr.csv", index=False)
    print(f"{len(jobs)} runs, {len(picks):,} picks in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
