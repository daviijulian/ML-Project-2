"""Select the 30 features used by every model, from the training pool only.

Preprocess the 94 features, drop near-constant ones (94 -> 92) and one of every
highly correlated pair (92 -> 84), rank the rest by random forest importance
averaged over 5 patient-grouped folds (seed 42), and keep the top 30. How the
number 30 was chosen is in notebooks/models/Data_preparation_and_LogisticRegression.ipynb.

Without options, the selection is only compared with results/selected_features.json.

Usage, from the project folder:
    python scripts/select_features.py          # check
    python scripts/select_features.py --save   # overwrite the saved list
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_data  # noqa: E402
from src.preprocessing import (FEATURES_PATH, Preprocessor, get_feature_cols, get_soft_labels,  # noqa: E402
                               load_selected_features, save_selected_features, select_features)


def main(save):
    """Run the selection on the training pool, then save it or compare it with the saved list."""
    train, _ = load_data()
    X = train[get_feature_cols(train)]
    features = select_features(Preprocessor().fit(X).transform(X), get_soft_labels(train), train["patient_id"].to_numpy())
    if save:
        save_selected_features(features)
        print(f"Saved {len(features)} features to {FEATURES_PATH.name}.")
    elif features == load_selected_features():
        print(f"OK: the same {len(features)} features, in the same order, as {FEATURES_PATH.name}.")
    else:
        sys.exit(f"The selection differs from {FEATURES_PATH.name}: {sorted(set(features) ^ set(load_selected_features()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--save", action="store_true", help="overwrite the saved list")
    main(parser.parse_args().save)
