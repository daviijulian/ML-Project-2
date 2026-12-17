"""Test KL of every segment in the final runs, for confidence intervals over patients.

al_final.py saves only the mean KL per round. This script rebuilds the labeled
set of every round from the saved votes per segment, refits the model and keeps
the KL of each test segment, averaged over the learning curve (the area used in
notebooks/ALfinal.ipynb). Output: results/al_final_<model>_segment_kl.npz with one
array per version and range, of shape (seeds, test segments).

Usage, from the project folder:
    caffeinate -i .venv/bin/python scripts/final_segment_scores.py spline_lr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from al_final import PLAN, START_VOTES, VERSIONS, load_final_split, model_maker  # noqa: E402
from src.active_learning import VotePool, fit_on_votes  # noqa: E402
from src.evaluation import segment_kl  # noqa: E402

RANGES = {"early": 5569, "middle": 2 * 5569, "whole": 36000}  # from the start to this many votes


def one_run(data, model_name, version, seed, record, saved_kl):
    """Rebuild every round of one run and average each test segment's KL over the learning curve."""
    X_pool, X_test = data[model_name]
    make_model = model_maker(model_name, X_pool)
    pool = VotePool(data["votes"], seed)
    kl = []
    for state, saved in zip(record.astype(int), saved_kl):
        while (pool.n_revealed < state).any():
            pool.reveal(np.flatnonzero(pool.n_revealed < state), 1)
        labeled = pool.labeled()
        model = fit_on_votes(make_model(seed), X_pool.iloc[labeled], pool.revealed_counts[labeled], VERSIONS[version][4])
        kl.append(segment_kl(data["y_test"], model.predict_proba(X_test)))
        assert np.isclose(kl[-1].mean(), saved, atol=1e-6)  # the same model as in the run
    votes_used = record.sum(axis=1)
    areas = {}
    for name, end in RANGES.items():
        if votes_used[-1] >= end:
            # Mean of the interpolated curve at 200 points, written as a weight per round
            grid = np.linspace(START_VOTES, end, 200)
            weights = np.array([np.interp(grid, votes_used, row).mean() for row in np.eye(len(votes_used))])
            areas[name] = weights @ np.array(kl)
    return version, seed, areas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(PLAN))
    model_name = parser.parse_args().model
    data = load_final_split()
    runs = pd.read_csv(PROJECT_DIR / "results" / f"al_final_{model_name}.csv")
    with np.load(PROJECT_DIR / "results" / f"al_final_{model_name}_segments.npz") as saved:
        jobs = [(version, seed, saved[f"{version}|{seed}"], run.sort_values("round")["kl"].to_numpy())
                for (version, seed), run in runs.groupby(["version", "seed"])]
    out = {}
    for version, seed, areas in Parallel(n_jobs=-1)(delayed(one_run)(data, model_name, *job) for job in jobs):
        for name, kl in areas.items():
            out.setdefault(f"{version}|{name}", {})[seed] = kl
    np.savez_compressed(PROJECT_DIR / "results" / f"al_final_{model_name}_segment_kl.npz",
                        **{key: np.stack([by_seed[s] for s in sorted(by_seed)]) for key, by_seed in out.items()})
    print("saved", {k: len(v) for k, v in out.items()})
