import numpy as np

from weldtwin import evaluate, models


def _score(name, ap, brier, seconds=1.0):
    return evaluate.Score(
        method=name,
        average_precision=ap,
        roc_auc=ap,
        balanced_accuracy=ap,
        brier=brier,
        seconds=seconds,
    )


def test_fixed_margin_rule_breaks_ties_on_calibration():
    scores = [
        _score("resnet18_gbm", 0.820, 0.14),
        _score("handmade_gbm", 0.815, 0.12),
        _score("handmade_logreg", 0.600, 0.20),
    ]
    assert evaluate.winner_by_margin(scores, tolerance=0.01).method == "handmade_gbm"


def test_fixed_margin_rule_respects_a_real_gap():
    scores = [
        _score("resnet18_gbm", 0.820, 0.14),
        _score("handmade_gbm", 0.700, 0.09),
    ]
    assert evaluate.winner_by_margin(scores, tolerance=0.01).method == "resnet18_gbm"


def test_paired_tie_sees_identical_methods_as_tied():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    groups = np.repeat(np.arange(60), 5)
    probability = y * 0.6 + rng.random(300) * 0.4
    verdict = evaluate.paired_tie(y, groups, probability, probability.copy(), resamples=120)
    assert verdict["tied"]
    assert abs(verdict["mean_difference"]) < 1e-9


def test_paired_tie_separates_a_real_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    groups = np.repeat(np.arange(80), 5)
    good = y * 0.9 + rng.random(400) * 0.1
    poor = rng.random(400)
    verdict = evaluate.paired_tie(y, groups, good, poor, resamples=200)
    assert not verdict["tied"]
    assert verdict["ci_low"] > 0


def test_winner_prefers_the_cheaper_deployment_among_tied_methods():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    groups = np.repeat(np.arange(80), 5)
    shared = y * 0.8 + rng.random(400) * 0.2
    scores = [
        _score("resnet18_gbm", 0.82, 0.14, seconds=40.0),
        _score("handmade_gbm", 0.81, 0.13, seconds=5.0),
    ]
    predictions = {"resnet18_gbm": shared, "handmade_gbm": shared.copy()}
    chosen, comparisons = evaluate.winner(scores, predictions, y, groups)
    assert chosen.method == "handmade_gbm"
    assert models.BY_NAME[chosen.method].deployment_cost == 0
    assert comparisons[0]["tied"]


def test_operating_point_reaches_the_recall_target():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    probability = y * 0.7 + rng.random(500) * 0.3
    point = evaluate.operating_point(y, probability, recall=0.9)
    assert point["recall"] >= 0.9 - 1e-9
    assert 0.0 <= point["precision"] <= 1.0
    assert point["missed_reworks"] <= int((1 - 0.9) * y.sum()) + 1
