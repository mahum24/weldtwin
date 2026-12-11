"""The candidate ways of deciding whether a weld needs rework.

Every candidate is the same shape: turn a crop into a fixed vector, then fit a
classifier on that vector. What changes is where the vector comes from and what
the classifier is, so the comparison in ``evaluate`` is between representations
and not between training recipes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

#: Probability a weld needs rework, below which it is let through. Chosen by
#: ``evaluate.operating_point`` from a recall target, not fixed here.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class Method:
    name: str
    representation: str
    estimator: Callable[[], object]
    note: str
    #: What this method costs to put on a shop-floor machine. 0 needs only
    #: numpy and scipy; 1 needs a deep-learning runtime and downloaded weights.
    #: This is the tie-break when the data cannot separate two methods, because
    #: a dependency someone has to install and keep working is a real cost and
    #: a tenth of a point of average precision inside the noise is not.
    deployment_cost: int = 0


def _logreg() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    )


def _gbm() -> object:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )


METHODS: tuple[Method, ...] = (
    Method(
        name="handmade_logreg",
        representation="handmade",
        estimator=_logreg,
        note="Intensity, colour, gradient, LBP and box shape into logistic regression.",
    ),
    Method(
        name="handmade_gbm",
        representation="handmade",
        estimator=_gbm,
        note="The same hand-made vector into gradient boosting.",
    ),
    Method(
        name="resnet18_logreg",
        representation="resnet18",
        estimator=_logreg,
        note="Frozen ImageNet ResNet18 features into logistic regression.",
        deployment_cost=1,
    ),
    Method(
        name="resnet18_gbm",
        representation="resnet18",
        estimator=_gbm,
        note="Frozen ImageNet ResNet18 features into gradient boosting.",
        deployment_cost=1,
    ),
    Method(
        name="mobilenet_logreg",
        representation="mobilenet_v3_small",
        estimator=_logreg,
        note="Frozen MobileNetV3-Small features, the cheapest learned option.",
        deployment_cost=1,
    ),
)

BY_NAME = {method.name: method for method in METHODS}


def majority_rate(y: np.ndarray) -> float:
    """What a model that always predicts the commoner class would score."""
    y = np.asarray(y)
    return float(max(y.mean(), 1.0 - y.mean()))
