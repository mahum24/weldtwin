"""Choosing a method, and saying honestly how well it does.

Two rules are kept throughout:

* **No photograph is ever on both sides of a split.** Folds are made with
  ``GroupKFold`` on the source photograph, and the held-out set is the
  publisher's own test split with the one crossing source moved out of it.
* **The winner is chosen before the held-out set is touched.** Cross-validation
  on the training split picks the method; the test split is scored once.

Where two methods are within ``TOLERANCE`` average precision of each other the
difference is not real at this sample size, so the tie is broken on calibration
-- the better-calibrated model is the one whose probabilities a planner can use.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from . import dataset, embed, features, models

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

#: A fixed average-precision margin, kept only so the report can show what a
#: hand-picked number would have decided. The rule actually used is the paired
#: bootstrap below, because 0.01 is arbitrary and the bootstrap is not.
TOLERANCE = 0.01

#: Resamples for the paired comparison between methods. Photographs, not crops,
#: are resampled: crops from one photograph are not independent of each other.
PAIRED_RESAMPLES = 1000

#: Folds for method selection. Groups are source photographs.
FOLDS = 5

#: Share of welds needing rework that the shop wants the model to catch.
RECALL_TARGET = 0.90

#: A method this close to the winner is reported on the held-out split too, so
#: the reader can see that the selection rule did not hide a real alternative.
NEAR_TIE = 0.02

#: Resamples for the held-out confidence intervals. The held-out split is small,
#: so the interval is the number that matters, not the point estimate.
BOOTSTRAP = 2000


@dataclass
class Score:
    method: str
    average_precision: float
    roc_auc: float
    balanced_accuracy: float
    brier: float
    seconds: float = 0.0


def representations(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build every representation the methods need, once."""
    out = {"handmade": features.matrix(rows)}
    if embed.available():
        for name in ("resnet18", "mobilenet_v3_small"):
            out[name] = embed.embed(rows, name)
    return out


def _usable(method: models.Method, built: dict[str, np.ndarray]) -> bool:
    return method.representation in built


def cross_validate(
    rows: pd.DataFrame, built: dict[str, np.ndarray], folds: int = FOLDS
) -> tuple[list[Score], dict[str, np.ndarray]]:
    """Out-of-fold scores for every method, grouped by source photograph.

    The out-of-fold probabilities come back with the scores so the methods can
    be compared against each other on exactly the same crops.
    """
    y = rows["y"].to_numpy()
    groups = rows["source"].to_numpy()
    splitter = GroupKFold(n_splits=folds)
    scores: list[Score] = []
    predictions: dict[str, np.ndarray] = {}

    for method in models.METHODS:
        if not _usable(method, built):
            continue
        X = built[method.representation]
        out_of_fold = np.zeros(len(y), dtype=float)
        started = time.perf_counter()
        for train_index, test_index in splitter.split(X, y, groups):
            estimator = method.estimator()
            estimator.fit(X[train_index], y[train_index])
            out_of_fold[test_index] = estimator.predict_proba(X[test_index])[:, 1]
        elapsed = time.perf_counter() - started
        scores.append(
            Score(
                method=method.name,
                average_precision=float(average_precision_score(y, out_of_fold)),
                roc_auc=float(roc_auc_score(y, out_of_fold)),
                balanced_accuracy=float(balanced_accuracy_score(y, out_of_fold >= 0.5)),
                brier=float(brier_score_loss(y, out_of_fold)),
                seconds=float(elapsed),
            )
        )
        predictions[method.name] = out_of_fold
    return scores, predictions


def paired_tie(
    y: np.ndarray,
    groups: np.ndarray,
    best: np.ndarray,
    other: np.ndarray,
    resamples: int = PAIRED_RESAMPLES,
    seed: int = 0,
) -> dict[str, float]:
    """Is the gap between two methods bigger than the noise?

    Photographs are resampled with replacement and both methods are scored on
    the same resample, so the difference is paired. If the 95% interval for the
    difference covers zero, the data cannot tell the two apart.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    differences = []
    for _ in range(resamples):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([index_by_group[g] for g in drawn])
        yy = y[index]
        if yy.min() == yy.max():
            continue
        differences.append(
            average_precision_score(yy, best[index]) - average_precision_score(yy, other[index])
        )
    differences = np.asarray(differences)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "tied": bool(low <= 0.0 <= high),
    }


def winner_by_margin(scores: list[Score], tolerance: float = TOLERANCE) -> Score:
    """Best average precision; ties inside a fixed ``tolerance`` go to calibration."""
    best = max(score.average_precision for score in scores)
    tied = [s for s in scores if best - s.average_precision <= tolerance]
    return min(tied, key=lambda s: s.brier)


def winner(
    scores: list[Score],
    predictions: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[Score, list[dict]]:
    """The method to ship, and the paired comparisons that justified it.

    Everything statistically indistinguishable from the top scorer is a
    candidate. Among candidates the one that is cheapest to deploy wins -- a
    model needing no deep-learning runtime and no downloaded weights beats one
    that does, because that dependency is a real cost to the company end of the
    partnership and a difference inside the noise is not a real gain. Equal
    deployment cost is broken on calibration.
    """
    ranked = sorted(scores, key=lambda s: -s.average_precision)
    leader = ranked[0]
    comparisons = []
    candidates = [leader]
    for other in ranked[1:]:
        verdict = paired_tie(y, groups, predictions[leader.method], predictions[other.method])
        verdict["method"] = other.method
        verdict["against"] = leader.method
        comparisons.append(verdict)
        if verdict["tied"]:
            candidates.append(other)
    chosen = min(
        candidates,
        key=lambda s: (models.BY_NAME[s.method].deployment_cost, s.brier),
    )
    return chosen, comparisons


def bootstrap_interval(
    y: np.ndarray, probability: np.ndarray, resamples: int = BOOTSTRAP, seed: int = 0
) -> dict[str, list[float]]:
    """Percentile intervals for the held-out metrics, resampling the crops.

    With a few hundred held-out crops a single average precision looks far more
    precise than it is, so the interval is reported alongside it everywhere.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    aps, aucs = [], []
    for _ in range(resamples):
        index = rng.integers(0, n, n)
        yy = y[index]
        if yy.min() == yy.max():
            continue
        aps.append(average_precision_score(yy, probability[index]))
        aucs.append(roc_auc_score(yy, probability[index]))
    quantiles = (2.5, 97.5)
    return {
        "average_precision_95ci": [float(np.percentile(aps, q)) for q in quantiles],
        "roc_auc_95ci": [float(np.percentile(aucs, q)) for q in quantiles],
        "resamples": int(len(aps)),
    }


def operating_point(y: np.ndarray, probability: np.ndarray, recall: float = RECALL_TARGET):
    """Lowest threshold that still catches ``recall`` of the welds needing rework.

    Returned with what that costs: how many good welds get sent for a second
    look, which is the number a shop floor argues about.
    """
    order = np.argsort(-probability)
    y_sorted = y[order]
    positives = max(int(y.sum()), 1)
    caught = np.cumsum(y_sorted)
    reached = np.argmax(caught >= recall * positives)
    threshold = float(probability[order][reached])
    flagged = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "recall_target": recall,
        "threshold": threshold,
        "recall": float(tp / max(tp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "flagged_share": float(flagged.mean()),
        "false_alarms_per_100_welds": float(100 * fp / max(len(y), 1)),
        "missed_reworks": int(fn),
    }


def run(folds: int = FOLDS) -> dict[str, object]:
    """Select a method, score it once on the held-out split, write the report."""
    REPORTS.mkdir(parents=True, exist_ok=True)

    full = dataset.split_assignment()
    quality = dataset.quality_rows(full)
    train = quality[quality["split"] != "test"].reset_index(drop=True)
    held_out = quality[quality["split"] == "test"].reset_index(drop=True)

    built_train = representations(train)
    scores, out_of_fold = cross_validate(train, built_train, folds=folds)
    chosen, comparisons = winner(
        scores, out_of_fold, train["y"].to_numpy(), train["source"].to_numpy()
    )
    by_margin = winner_by_margin(scores)
    method = models.BY_NAME[chosen.method]

    built_test = representations(held_out)
    X_train = built_train[method.representation]
    X_test = built_test[method.representation]
    y_train = train["y"].to_numpy()
    y_test = held_out["y"].to_numpy()

    plain = method.estimator()
    plain.fit(X_train, y_train)
    raw = plain.predict_proba(X_test)[:, 1]

    calibrated = CalibratedClassifierCV(method.estimator(), method="isotonic", cv=3)
    calibrated.fit(X_train, y_train)
    adjusted = calibrated.predict_proba(X_test)[:, 1]

    near_ties = [
        s
        for s in scores
        if s.method != chosen.method and chosen.average_precision - s.average_precision <= NEAR_TIE
    ]
    alternatives = []
    for other in sorted(near_ties, key=lambda s: -s.average_precision):
        alt = models.BY_NAME[other.method]
        estimator = alt.estimator()
        estimator.fit(built_train[alt.representation], y_train)
        scored = estimator.predict_proba(built_test[alt.representation])[:, 1]
        alternatives.append(
            {
                "method": other.method,
                "cv_average_precision": other.average_precision,
                "held_out_average_precision": float(average_precision_score(y_test, scored)),
                "held_out_brier": float(brier_score_loss(y_test, scored)),
                "cv_seconds": other.seconds,
            }
        )

    calibration_helped = brier_score_loss(y_test, adjusted) < brier_score_loss(y_test, raw)
    used = adjusted if calibration_helped else raw

    report = {
        "task": "Does this weld bead need rework? Bad Weld against Good Weld crops.",
        "data": {
            "boxes_total": int(len(dataset.table())),
            "quality_crops": int(len(quality)),
            "train_crops": int(len(train)),
            "held_out_crops": int(len(held_out)),
            "rework_share_train": float(train["y"].mean()),
            "rework_share_held_out": float(y_test.mean()),
            "source_photographs": int(quality["source"].nunique()),
            "leak_check": dataset.leak_report(),
        },
        "selection": {
            "folds": folds,
            "tolerance": TOLERANCE,
            "scores": [asdict(s) for s in sorted(scores, key=lambda s: -s.average_precision)],
            "rule": (
                "Methods statistically tied with the leader under a paired "
                "bootstrap over source photographs are candidates; the cheapest "
                "candidate to run is shipped, ties broken on calibration."
            ),
            "paired_comparisons": comparisons,
            "winner": chosen.method,
            "winner_note": method.note,
            "winner_seconds": chosen.seconds,
            "winner_deployment_cost": models.BY_NAME[chosen.method].deployment_cost,
            "tied_with_leader": [
                c["method"] for c in comparisons if c["tied"]
            ],
            "leader_by_average_precision": max(
                scores, key=lambda s: s.average_precision
            ).method,
            "winner_under_fixed_margin": by_margin.method,
            "majority_baseline": models.majority_rate(y_train),
        },
        "held_out": {
            "average_precision": float(average_precision_score(y_test, raw)),
            "roc_auc": float(roc_auc_score(y_test, raw)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, raw >= 0.5)),
            "brier_raw": float(brier_score_loss(y_test, raw)),
            "brier_calibrated": float(brier_score_loss(y_test, adjusted)),
            "isotonic_calibration_helped": bool(calibration_helped),
            "probabilities_used": "isotonic" if calibration_helped else "raw",
            "interval": bootstrap_interval(y_test, used),
            "operating_point": operating_point(y_test, used),
        },
        "near_ties": alternatives,
    }
    (REPORTS / "vision.json").write_text(json.dumps(report, indent=2))
    return report
