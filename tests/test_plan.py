import numpy as np
import pandas as pd

from weldtwin import plan


def _joints(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "model": ["test"] * n,
            "name_a": [f"a{i}" for i in range(n)],
            "name_b": [f"b{i}" for i in range(n)],
            "class_a": ["IfcBeam"] * n,
            "class_b": ["IfcColumn"] * n,
            "weld_length_m": rng.uniform(1, 20, n),
            "criticality": rng.uniform(0.2, 1.0, n),
        }
    )


def test_probability_rises_with_weld_length():
    risk = plan.JointRisk(rate_per_m=0.05)
    short, long = risk.probability([1.0], [0.5])[0], risk.probability([20.0], [0.5])[0]
    assert 0 < short < long < 1


def test_zero_length_weld_cannot_carry_a_defect():
    assert plan.JointRisk().probability([0.0], [1.0])[0] == 0.0


def test_awkward_joints_are_rated_higher():
    risk = plan.JointRisk(rate_per_m=0.05, awkward_factor=2.0, awkward_above=0.75)
    easy = risk.probability([10.0], [0.5])[0]
    awkward = risk.probability([10.0], [0.9])[0]
    assert awkward > easy


def test_calibrate_reproduces_the_observed_rate():
    risk = plan.JointRisk().calibrate(observed_rate=0.12, mean_length_m=8.0)
    assert np.isclose(risk.probability([8.0], [0.0])[0], 0.12)


def test_calibrate_only_moves_the_rate():
    base = plan.JointRisk()
    tuned = base.calibrate(0.2, 5.0)
    assert tuned.awkward_factor == base.awkward_factor
    assert tuned.awkward_above == base.awkward_above
    assert tuned.rate_per_m != base.rate_per_m


def test_risk_ordering_is_at_least_as_good_as_the_alternatives():
    detector = plan.Detector(recall=0.9, precision=0.8, flagged_share=0.5)
    scored = plan.score(_joints(), plan.JointRisk(), detector)
    curves = {
        order: plan.coverage_curve(scored, order).set_index("capacity_share")[
            "risk_retired_share"
        ]
        for order in plan.ORDERS
    }
    for order in ("longest_weld", "as_modelled"):
        assert (curves["risk"] >= curves[order] - 1e-9).all()


def test_coverage_curve_starts_at_nothing_and_ends_at_everything():
    detector = plan.Detector(recall=0.9, precision=0.8, flagged_share=0.5)
    scored = plan.score(_joints(), plan.JointRisk(), detector)
    curve = plan.coverage_curve(scored, "risk")
    assert np.isclose(curve["risk_retired_share"].iloc[0], 0.0)
    assert np.isclose(curve["risk_retired_share"].iloc[-1], 1.0)


def test_plan_never_finds_more_defects_than_are_present():
    detector = plan.Detector(recall=0.9, precision=0.8, flagged_share=0.5)
    result = plan.plan(_joints(), plan.JointRisk(), detector, capacity_share=0.5)
    found = result["recommendation"]["expected_defects_found"]
    present = result["population"]["expected_defects_present"]
    assert 0 <= found <= present
    assert np.isclose(
        result["recommendation"]["expected_defects_missed"], present - found
    )


def test_full_capacity_retires_all_the_risk_the_detector_can():
    detector = plan.Detector(recall=1.0, precision=1.0, flagged_share=1.0)
    result = plan.plan(_joints(), plan.JointRisk(), detector, capacity_share=1.0)
    assert np.isclose(result["recommendation"]["risk_retired_share"], 1.0)


def test_sensitivity_reports_every_rate_it_was_given():
    detector = plan.Detector(recall=0.9, precision=0.8, flagged_share=0.5)
    rates = (0.01, 0.05)
    out = plan.sensitivity(_joints(), detector, rates=rates)
    assert [row["defect_rate_per_m"] for row in out] == list(rates)
