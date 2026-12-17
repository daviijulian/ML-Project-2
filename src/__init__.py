"""Shared code of the project: data loading here, the rest in the modules of this package."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VOTE_COLS = ["seizure_vote", "lpd_vote", "gpd_vote",
             "lrda_vote", "grda_vote", "other_vote"]

def load_data(include_low_votes=False):
    """Load the prepared data as (train, test): one row per segment with features, votes and group.

    train is the training pool (group train_pool, at least 5 votes), or the pool plus the
    segments with 1-4 votes if include_low_votes is True. test is the held-out test set
    (at least 10 votes). The other segments of test patients are never returned.
    """
    feats = pd.read_csv(f"{DATA_DIR}/features.csv")
    labels = pd.read_csv(f"{DATA_DIR}/label.csv")
    split = pd.read_csv(f"{DATA_DIR}/train_test.csv")[["segment_id", "group"]]
    df = feats.merge(labels.drop(columns="patient_id"), on="segment_id").merge(split, on="segment_id")

    train_groups = ["train_pool"] + (["excluded_low_votes"] if include_low_votes else [])
    train = df[df.group.isin(train_groups)]
    test = df[df.group == "test"]          # excluded_test_patient is never used
    return train, test
