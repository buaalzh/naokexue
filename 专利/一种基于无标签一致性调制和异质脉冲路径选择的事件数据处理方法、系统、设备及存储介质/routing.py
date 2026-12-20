"""Training-only selection and deterministic conditional execution."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from spiking import BRANCHES, Pathway, aggregate

CS = (0.1, 1.0, 10.0)
THRESHOLDS = tuple(i / 20 for i in range(21))
FOLDS = 5


def basic(frames, c):
    grid = frames.reshape(len(frames), -1, c.bins)
    total = grid.sum(axis=2)
    groups = min(128, total.shape[1])
    pooled = np.add.reduceat(
        total, np.arange(groups) * total.shape[1] // groups, axis=1
    )
    return np.column_stack(
        (
            np.log1p(grid.sum(axis=1)),
            np.log1p(pooled),
            np.log1p(total.max(axis=1)),
            (total > 0).mean(axis=1),
        )
    )


def classifier(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def select_c_cv(features, labels, folds):
    best = None
    for C in CS:
        scores = []
        oof = np.empty((len(labels), len(np.unique(labels))))
        for fit_idx, val_idx in folds:
            model = classifier(C).fit(features[fit_idx], labels[fit_idx])
            oof[val_idx] = model.predict_proba(features[val_idx])
            scores.append(model.score(features[val_idx], labels[val_idx]))
        score = float(np.mean(scores))
        if best is None or score > best[0]:
            best = (score, C, oof)
    return best


def check_keys(events, keys):
    if (
        keys.shape != (len(events),)
        or keys.dtype.kind not in "iu"
        or len(events) == 0
        or keys.min() < 0
        or len(np.unique(keys)) != len(keys)
    ):
        raise ValueError("Each sample requires a unique nonnegative integer ID")


@dataclass(frozen=True)
class Model:
    config: object
    paths: tuple
    base: object
    fusion: object
    threshold: float

    def predict(self, events, keys):
        check_keys(events, keys)
        c = self.config
        frames = np.stack([aggregate(e, c) for e in events])
        x = basic(frames, c)
        probs = self.base.predict_proba(x)
        low = np.flatnonzero(probs.max(axis=1) < self.threshold)
        if low.size:
            features = np.stack([
                np.concatenate([path.simulate(frames[i], keys[i]) for path in self.paths])
                for i in low
            ])
            probs[low] = self.fusion.predict_proba(np.column_stack((x[low], features)))
        return dict(
            prediction=self.base.classes_[probs.argmax(axis=1)],
            probabilities=probs,
        )


def fit(events, keys, labels, c):
    check_keys(events, keys)
    if labels.shape != keys.shape or labels.dtype.kind not in "iuU":
        raise ValueError("One integer or text class per training sample required")
    classes, counts = np.unique(labels, return_counts=True)
    if len(counts) < 2 or counts.min() < FOLDS:
        raise ValueError("Need at least two classes with five training samples each")
    frames = np.stack([aggregate(e, c) for e in events])
    paths = {name: Pathway(c, name) for name in BRANCHES}
    bank = {}
    for name, path in paths.items():
        path.train(events, keys, frames)
        bank[name] = np.stack([path.simulate(x, k) for x, k in zip(frames, keys)])
    folds = list(
        StratifiedKFold(FOLDS, shuffle=True, random_state=c.seed).split(frames, labels)
    )
    best_score = -np.inf
    # Ties favor fewer paths, then the fixed branch order.
    for count in range(1, len(BRANCHES) + 1):
        for names in combinations(BRANCHES, count):
            score, _, _ = select_c_cv(
                np.hstack([bank[n] for n in names]), labels, folds
            )
            if score > best_score:
                best_score, selected = score, names
    z = np.hstack([bank[n] for n in selected])
    x = basic(frames, c)
    joint = np.column_stack((x, z))
    _, base_c, b = select_c_cv(x, labels, folds)
    _, fusion_c, f = select_c_cv(joint, labels, folds)
    scores = []
    for tau in THRESHOLDS:
        routed = np.where(b.max(axis=1, keepdims=True) < tau, f, b)
        correct = classes[routed.argmax(axis=1)] == labels
        scores.append(float(np.mean([correct[val].mean() for _, val in folds])))
    threshold = THRESHOLDS[int(np.argmax(scores))]
    return Model(
        c,
        tuple(paths[n] for n in selected),
        classifier(base_c).fit(x, labels),
        classifier(fusion_c).fit(joint, labels),
        threshold,
    )
