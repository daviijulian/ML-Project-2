"""Simulated active learning: experts' votes are hidden and revealed one at a time."""
import numpy as np
import pandas as pd

from .evaluation import evaluate


def expand_votes(vote_counts, seed):
    """Turn vote counts into one row per expert vote, in a random order per segment.

    vote_counts: (n_segments, 6) integer counts, classes in the order of CLASS_NAMES.
    seed: sets the order. The same seed always gives the same order, so every
    strategy run with that seed sees the same votes for the same segment.

    The dataset has counts only, so the experts' real voting order is unknown.

    Returns a table sorted by segment and vote_number:
        segment      row position of the segment in vote_counts
        vote_number  0 for the first vote revealed, 1 for the second, ...
        label        class index of the vote
    """
    vote_counts = np.asarray(vote_counts)
    n_segments, n_classes = vote_counts.shape

    # One row per vote: repeat each (segment, class) pair as often as it was voted for
    counts = vote_counts.ravel()
    votes = pd.DataFrame({
        "segment": np.repeat(np.repeat(np.arange(n_segments), n_classes), counts),
        "label": np.repeat(np.tile(np.arange(n_classes), n_segments), counts),
    })

    # Shuffle all votes, then group them by segment. A stable sort keeps the shuffled order inside each one.
    order = np.random.default_rng(seed).permutation(len(votes))
    votes = votes.iloc[order].sort_values("segment", kind="stable", ignore_index=True)
    votes["vote_number"] = votes.groupby("segment").cumcount()
    return votes[["segment", "vote_number", "label"]]


class VotePool:
    """Keeps track of which votes have been revealed so far in one simulation run.

    vote_counts: (n_segments, 6) integer counts, classes in the order of CLASS_NAMES.
    seed: sets the order in which each segment's votes are revealed.

    A revealed vote is never revealed again. A segment with no votes left can
    no longer be chosen. Strategies and models should only read the revealed
    votes (revealed_counts, soft_labels), never the hidden ones.
    """

    def __init__(self, vote_counts, seed):
        vote_counts = np.asarray(vote_counts)
        votes = expand_votes(vote_counts, seed)
        self._labels = votes["label"].to_numpy()
        self._n_votes = vote_counts.sum(axis=1)                 # votes each segment has in total
        self._first_row = np.cumsum(self._n_votes) - self._n_votes  # where each segment's votes start
        self.revealed_counts = np.zeros_like(vote_counts)       # votes seen so far, per segment and class

    @property
    def n_revealed(self):
        """Votes revealed so far for each segment."""
        return self.revealed_counts.sum(axis=1)

    @property
    def votes_used(self):
        """Total votes revealed so far: the cost of the run."""
        return int(self.revealed_counts.sum())

    def labeled(self):
        """Segments with at least one revealed vote."""
        return np.flatnonzero(self.n_revealed > 0)

    def candidates(self, allow_revote):
        """Segments that can be chosen next.

        Without revotes, only segments with no revealed votes. With revotes,
        every segment that still has hidden votes.
        """
        has_hidden = self.n_revealed < self._n_votes
        if not allow_revote:
            has_hidden &= self.n_revealed == 0
        return np.flatnonzero(has_hidden)

    def reveal(self, segments, votes_per_segment=1):
        """Reveal the next vote(s) of each segment and return how many were revealed.

        votes_per_segment=None reveals all remaining votes. A segment with
        fewer votes left than asked for reveals what it has.
        """
        segments = np.asarray(segments, dtype=int)
        if len(np.unique(segments)) != len(segments):
            raise ValueError("A segment can be chosen only once per call.")
        if votes_per_segment is not None and votes_per_segment < 1:
            raise ValueError("votes_per_segment must be at least 1, or None for all.")
        n_left = (self._n_votes - self.n_revealed)[segments]
        if (n_left == 0).any():
            raise ValueError("A chosen segment has no votes left.")

        n_new = n_left if votes_per_segment is None else np.minimum(n_left, votes_per_segment)
        next_rows = self._first_row[segments] + self.n_revealed[segments]
        for segment, row, n in zip(segments, next_rows, n_new):
            np.add.at(self.revealed_counts[segment], self._labels[row:row + n], 1)
        return int(n_new.sum())

    def soft_labels(self):
        """Labeled segments and their vote shares, from revealed votes only."""
        segments = self.labeled()
        counts = self.revealed_counts[segments]
        return segments, counts / counts.sum(axis=1, keepdims=True)


def random_score(proba, rng):
    """The same chance for every segment, whatever the model predicts."""
    return rng.random(len(proba))


def entropy_score(proba, rng=None):
    """High when the predicted probability is spread over many classes."""
    return -(proba * np.log(np.clip(proba, 1e-12, 1))).sum(axis=1)


def least_confidence_score(proba, rng=None):
    """High when even the most likely class has a low probability."""
    return 1 - proba.max(axis=1)


# Every strategy turns predicted probabilities into one score per segment; the highest scores are chosen.
STRATEGIES = {
    "random": random_score,
    "entropy": entropy_score,
    "least_confidence": least_confidence_score,
}


def _rows(X, positions):
    return X.iloc[positions] if hasattr(X, "iloc") else X[positions]


def out_of_sample_proba(new_model, X, pool, targets, n_folds, rng, groups=None):
    """Predict labeled segments with models that never saw them.

    The labeled segments are split into n_folds folds; each fold is predicted
    by a fresh model trained on the other folds' revealed votes. With groups
    (patient IDs, in pool order), whole patients are assigned to folds at
    random, so no model sees another segment of the same patient.

    new_model: function with no arguments that returns a new, unfitted model.
    targets: labeled segments to predict (row positions in the pool).
    rng: numpy random generator for the fold split.

    Returns predictions for targets, in the same order.
    """
    segments, shares = pool.soft_labels()
    if groups is None:
        fold = rng.permutation(len(segments)) % n_folds
    else:
        patients, patient_of_segment = np.unique(np.asarray(groups)[segments], return_inverse=True)
        fold = (rng.permutation(len(patients)) % n_folds)[patient_of_segment]

    fold_of_target = fold[np.searchsorted(segments, targets)]  # segments is sorted
    proba = None
    for f in range(n_folds):
        held_out = fold_of_target == f
        if not held_out.any():
            continue
        model = new_model().fit(_rows(X, segments[fold != f]), shares[fold != f])
        fold_proba = model.predict_proba(_rows(X, targets[held_out]))
        if proba is None:
            proba = np.empty((len(targets), fold_proba.shape[1]))
        proba[held_out] = fold_proba
    return proba


def candidate_proba(model, pool, X, candidates, new_model=None, oos_folds=None, oos_rng=None, groups=None):
    """Predictions for the candidates that the strategies score.

    New candidates are predicted by model (trained on all labeled segments).
    With oos_folds, labeled candidates are instead predicted out of sample
    (see out_of_sample_proba), so their score does not just echo their own
    revealed votes.
    """
    proba = model.predict_proba(_rows(X, candidates))
    labeled = pool.n_revealed[candidates] > 0
    if oos_folds and labeled.any():
        proba = proba.copy()
        proba[labeled] = out_of_sample_proba(new_model, X, pool, candidates[labeled], oos_folds, oos_rng, groups)
    return proba


def select_next(model, select_strategy, allow_revote, N, pool, X, rng,
                new_model=None, oos_folds=None, oos_rng=None, groups=None):
    """Choose the next N segments to get votes for.

    model: fitted model with predict_proba (not used by the random strategy).
    select_strategy: a name from STRATEGIES.
    allow_revote: False = only segments with no revealed votes,
        True = also segments that already have votes but still hide some.
    N: number of segments to choose. Fewer are returned if fewer are left.
    pool: the VotePool of this run.
    X: features of all segments in the pool, in the same order as the pool.
    rng: numpy random generator of this run, for random choices and ties.
    new_model, oos_folds, oos_rng, groups: optional out-of-sample scoring of
        labeled candidates, see candidate_proba. oos_rng is separate from rng,
        so turning it on does not change the random choices.

    Label-aware strategies (see LABEL_AWARE_STRATEGIES) also read the
    revealed votes of the candidates, never the hidden ones.

    Returns the chosen segments as row positions, highest score first.
    """
    if select_strategy not in STRATEGIES and not is_label_aware(select_strategy):
        raise ValueError(f"Unknown strategy {select_strategy!r}. Choose from "
                         f"{list(STRATEGIES) + LABEL_AWARE_STRATEGIES}.")
    if oos_folds and (new_model is None or oos_rng is None):
        raise ValueError("Out-of-sample scoring needs new_model and oos_rng.")
    candidates = pool.candidates(allow_revote)
    if len(candidates) == 0:
        return candidates

    oos = dict(new_model=new_model, oos_folds=oos_folds, oos_rng=oos_rng, groups=groups)
    if select_strategy == "lmu":
        proba = candidate_proba(model, pool, X, candidates, **oos)
        scores = lmu_score(proba, pool.revealed_counts[candidates])
        return _top(candidates, scores, N, rng)
    if is_label_aware(select_strategy):
        return _select_split(select_strategy, model, N, pool, X, candidates, rng, oos)

    if select_strategy == "random":
        proba = np.empty((len(candidates), 0))  # no predictions needed
    else:
        proba = candidate_proba(model, pool, X, candidates, **oos)
    scores = STRATEGIES[select_strategy](proba, rng)
    return _top(candidates, scores, N, rng)


def _top(candidates, scores, N, rng):
    """The N candidates with the highest scores; ties are broken at random instead of by row position."""
    order = np.lexsort((rng.random(len(candidates)), -scores))
    return candidates[order[:N]]


# Label-aware relabeling (Sheng et al. 2008, Lin et al. 2016)

def label_uncertainty(counts):
    """How unsettled each segment's revealed votes are: 1 with no votes, smaller with every vote.

    counts: (n_segments, K) revealed votes. The shares are smoothed with one
    extra vote per class, p = (c + 1) / (n + K); their Gini impurity is scaled
    to 0-1 and divided by n + 1, so a segment cannot stay uncertain forever.
    """
    counts = np.asarray(counts, dtype=float)
    n_classes = counts.shape[1]
    n = counts.sum(axis=1)
    p = (counts + 1) / (n[:, None] + n_classes)
    impurity = (p * (1 - p)).sum(axis=1) / (1 - 1 / n_classes)
    return impurity / (n + 1)


def lmu_score(proba, counts):
    """sqrt(model uncertainty x label uncertainty); model uncertainty = entropy scaled to 0-1."""
    model_uncertainty = entropy_score(proba) / np.log(proba.shape[1])
    return np.sqrt(np.clip(model_uncertainty, 0, None) * label_uncertainty(counts))


# lmu scores every candidate together. The split strategies divide each round between
# relabels (labeled segments, ranked by lmu) and new segments (ranked by entropy):
#   hybrid_<r>         a share r of the picks goes to relabels, e.g. hybrid_0.3
#   sequential         new segments first; relabels only once no new segment is left
#   sequential_random  the same, but both groups are ranked at random
LABEL_AWARE_STRATEGIES = ["lmu", "hybrid_<r>", "sequential", "sequential_random"]


def is_label_aware(name):
    if name in ("lmu", "sequential", "sequential_random"):
        return True
    if name.startswith("hybrid_"):
        try:
            return 0 <= float(name.split("_", 1)[1]) <= 1
        except ValueError:
            return False
    return False


def relabel_share(name):
    """The share r of each round that goes to relabels (0 for sequential)."""
    return float(name.split("_", 1)[1]) if name.startswith("hybrid_") else 0.0


def _select_split(name, model, N, pool, X, candidates, rng, oos):
    is_labeled = pool.n_revealed[candidates] > 0
    relabel, new = candidates[is_labeled], candidates[~is_labeled]

    # Relabels get their share, new segments the rest; if one group runs short, the other fills in
    n_relabel = min(round(relabel_share(name) * N), len(relabel))
    n_new = min(N - n_relabel, len(new))
    n_relabel = min(N - n_new, len(relabel))

    chosen = []
    if n_relabel:
        if name == "sequential_random":
            scores = rng.random(len(relabel))
        else:
            proba = candidate_proba(model, pool, X, relabel, **oos)
            scores = lmu_score(proba, pool.revealed_counts[relabel])
        chosen.append(_top(relabel, scores, n_relabel, rng))
    if n_new:
        if name == "sequential_random":
            scores = rng.random(len(new))
        else:
            scores = entropy_score(model.predict_proba(_rows(X, new)))
        chosen.append(_top(new, scores, n_new, rng))
    return np.concatenate(chosen) if chosen else candidates[:0]


def run_simulation(make_model, X, vote_counts, X_eval, y_eval, select_strategy, allow_revote,
                   seed, start_size, N, budget, votes_per_segment=1, start_votes=1,
                   N_late=None, X_test=None, y_test=None, oos_folds=None, groups=None, on_pick=None):
    """Simulate one annotation session and score the model after every round.

    Round 0 reveals votes for random segments. Every later round chooses N
    segments with the strategy, reveals their votes and retrains from scratch.

    make_model: function of the seed that returns a new, unfitted model.
    X, vote_counts: features and hidden votes of the pool, in the same order.
    X_eval, y_eval: features and vote shares to score on. They are only used
        for the reported scores, never for choosing segments.
    select_strategy, allow_revote, N: see select_next.
    N_late: segments to choose per round once the votes used reach the number
        of segments in the pool (one vote per segment on average). None keeps N.
    X_test, y_test: optional second set to score on, such as the real test
        set. Its scores go in the columns test_kl and test_macro_f1. Like the
        evaluation set, it is never used for choosing segments.
    oos_folds, groups: score labeled candidates out of sample with this many
        folds, split by patient if groups (patient IDs in pool order) is
        given. None keeps the old behaviour.
    on_pick: optional function on_pick(round, model, pool, chosen), called
        after every choice and before the chosen votes are revealed, to study
        the picks. It must not change the pool. None does nothing.
    seed: sets the starting segments, the vote order, the random choices and
        the model. Runs with the same seed start from the same segments and
        votes, whatever their strategy.
    start_size: number of random segments in round 0.
    budget: most votes to spend in total, including round 0.
    votes_per_segment, start_votes: votes revealed per chosen segment in later
        rounds and in round 0. None = all its votes, which can overshoot the
        budget in the last round.

    Stops when the budget is spent or no segment can be chosen. Returns one
    row per round, with never_seen = share of the pool's segments with no
    revealed vote yet.
    """
    # Separate generators, so a strategy's random numbers cannot change the starting set
    start_rng = np.random.default_rng([seed, 1])
    select_rng = np.random.default_rng([seed, 2])
    oos_rng = np.random.default_rng([seed, 4])  # only used for out-of-sample folds

    pool = VotePool(vote_counts, seed)
    chosen = start_rng.choice(len(X), start_size, replace=False)
    n_relabeled = 0
    pool.reveal(chosen, start_votes)

    rows = []
    while True:
        # Train on the revealed votes only, then score
        segments, shares = pool.soft_labels()
        model = make_model(seed).fit(X.iloc[segments], shares)
        row = {
            "strategy": select_strategy, "allow_revote": allow_revote, "seed": seed, "round": len(rows),
            "votes_used": pool.votes_used, "labeled_segments": len(segments),
            "never_seen": 1 - len(segments) / len(X),
            "chosen": len(chosen), "relabeled": n_relabeled,
            **evaluate(y_eval, model.predict_proba(X_eval)),
        }
        if X_test is not None:
            row.update({f"test_{name}": score
                        for name, score in evaluate(y_test, model.predict_proba(X_test)).items()})
        rows.append(row)

        # Choose the next segments, without spending more than the budget
        votes_left = budget - pool.votes_used
        n_affordable = votes_left if votes_per_segment is None else votes_left // votes_per_segment
        if n_affordable <= 0:
            break
        n_picks = N if N_late is None or pool.votes_used < len(X) else N_late
        chosen = select_next(model, select_strategy, allow_revote, min(n_picks, n_affordable), pool, X, select_rng,
                             new_model=lambda: make_model(seed), oos_folds=oos_folds, oos_rng=oos_rng, groups=groups)
        if len(chosen) == 0:
            break
        n_relabeled = int((pool.n_revealed[chosen] > 0).sum())
        if on_pick is not None:
            on_pick(len(rows) - 1, model, pool, chosen)
        pool.reveal(chosen, votes_per_segment)

    return pd.DataFrame(rows)
