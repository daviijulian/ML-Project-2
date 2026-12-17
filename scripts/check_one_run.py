"""Replay the start of one final run and compare it with the saved results.

A quick test that the simulation runs end to end and gives the same numbers as
results/al_final_<model>.csv, without rerunning everything. Nothing is saved.

Usage, from the project folder:
    python scripts/check_one_run.py                                        # spline LR, entropy with revotes, seed 0
    python scripts/check_one_run.py --model xgboost --version "1 vote: lmu" --seed 3 --budget 3000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from al_final import PLAN, PROJECT_DIR, load_final_split, one_run


def main(model, version, seed, budget):
    """Run one version up to `budget` votes and check every complete round against the saved run."""
    started = time.time()
    curve, _ = one_run(load_final_split(), model, version, seed, budget=budget)
    saved = pd.read_csv(PROJECT_DIR / "results" / f"al_final_{model}.csv")
    saved = saved[(saved["version"] == version) & (saved["seed"] == seed)]
    both = curve.merge(saved, on=["round", "votes_used"], suffixes=("", "_saved"))  # a cut-off last round has no match
    print(both[["round", "votes_used", "labeled_segments", "kl", "kl_saved"]].round(4).to_string(index=False))
    print(f"{model}, {version}, seed {seed}: {len(both)} rounds in {time.time() - started:.0f} s")
    if len(both) < len(curve) - 1 or not np.allclose(both["kl"], both["kl_saved"], atol=1e-6):
        sys.exit("The run differs from the saved results.")
    print("OK: the same test KL as the saved run in every round.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=list(PLAN), default="spline_lr")
    parser.add_argument("--version", default="1 vote: entropy, revotes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=4000, help="stop after this many votes")
    args = parser.parse_args()
    main(args.model, args.version, args.seed, args.budget)
