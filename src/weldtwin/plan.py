"""Deciding which welds to inspect, and what that decision is worth.

The vision model says how well a weld can be judged from a photograph. The twin
says how many welds there are, how long they run and what each one holds up.
Neither on its own answers the question a fabrication shop asks, which is:

    we can inspect a fraction of the welds this shift -- which ones?

One number cannot be taken from public data: how often a weld carries a defect
in the first place. No open dataset links weld photographs to IFC elements, and
inventing a linkage would make every number downstream fiction. So the defect
rate is a stated parameter with a stated default, exposed on ``JointRisk`` and
fitted to a company's own first-article records through ``calibrate``. Every
figure the planner reports moves with it, and the report says which figures do.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class JointRisk:
    """How likely a joint is to carry a defect, before anyone looks at it.

    A weld is treated as a run of independent opportunities to go wrong, so the
    chance of at least one defect over ``length`` metres is
    ``1 - exp(-rate_per_m * length * factor)``. The factor lets a joint between
    two heavy members, welded in position, be dirtier than a bench weld.
    """

    #: Defects per metre of weld, before any adjustment. The default is a round
    #: placeholder, not a measurement: it is the number to replace first.
    rate_per_m: float = 0.02

    #: Multiplier applied to joints above ``awkward_above`` criticality, where
    #: access is usually worse and the weld is made in position.
    awkward_factor: float = 1.5
    awkward_above: float = 0.75

    def probability(self, length_m, criticality) -> np.ndarray:
        length = np.asarray(length_m, dtype=float)
        critical = np.asarray(criticality, dtype=float)
        factor = np.where(critical >= self.awkward_above, self.awkward_factor, 1.0)
        rate = np.clip(self.rate_per_m, 0.0, None) * np.clip(length, 0.0, None) * factor
        return 1.0 - np.exp(-rate)

    def calibrate(self, observed_rate: float, mean_length_m: float) -> "JointRisk":
        """Rescale ``rate_per_m`` so the model reproduces a measured rate.

        ``observed_rate`` is the share of joints a shop's own records show as
        needing rework, and ``mean_length_m`` the mean weld length those records
        cover. Only the per-metre rate moves; the shape of the model does not.
        """
        observed_rate = float(np.clip(observed_rate, 1e-6, 1 - 1e-6))
        mean_length_m = max(float(mean_length_m), 1e-6)
        return replace(self, rate_per_m=-np.log(1.0 - observed_rate) / mean_length_m)


@dataclass(frozen=True)
class Detector:
    """What the shipped vision model does at its chosen operating point."""

    recall: float
    precision: float
    flagged_share: float

    @classmethod
    def from_report(cls, report: dict) -> "Detector":
        point = report["held_out"]["operating_point"]
        return cls(
            recall=float(point["recall"]),
            precision=float(point["precision"]),
            flagged_share=float(point["flagged_share"]),
        )


def score(joints: pd.DataFrame, risk: JointRisk, detector: Detector) -> pd.DataFrame:
    """Per-joint expected defects, and the risk inspecting it would retire."""
    frame = joints.copy()
    frame["defect_probability"] = risk.probability(
        frame["weld_length_m"], frame["criticality"]
    )
    frame["expected_defects"] = frame["defect_probability"]
    frame["risk"] = frame["defect_probability"] * frame["criticality"]
    frame["risk_retired_if_inspected"] = frame["risk"] * detector.recall
    frame["second_look_cost"] = frame["defect_probability"].where(
        frame["defect_probability"] > 0, 0.0
    )
    return frame.sort_values("risk_retired_if_inspected", ascending=False).reset_index(
        drop=True
    )


#: Orders a shop could inspect in. ``risk`` is what the twin plus the detector
#: recommend; the other two are what gets done without them, and exist so the
#: report can say what the recommendation is actually worth.
ORDERS = ("risk", "longest_weld", "as_modelled")


def order_by(frame: pd.DataFrame, order: str, seed: int = 0) -> pd.DataFrame:
    if order == "risk":
        return frame.sort_values("risk_retired_if_inspected", ascending=False)
    if order == "longest_weld":
        return frame.sort_values("weld_length_m", ascending=False)
    if order == "as_modelled":
        return frame.sample(frac=1.0, random_state=seed)
    raise KeyError(f"unknown order {order!r}; have {ORDERS}")


def coverage_curve(frame: pd.DataFrame, order: str, steps: int = 21) -> pd.DataFrame:
    """Share of total risk retired as inspection capacity grows from 0 to all."""
    ordered = order_by(frame, order)
    total = float(frame["risk_retired_if_inspected"].sum())
    rows = []
    for fraction in np.linspace(0.0, 1.0, steps):
        take = int(round(fraction * len(ordered)))
        head = ordered.head(take)
        rows.append(
            {
                "order": order,
                "capacity_share": float(fraction),
                "joints_inspected": take,
                "weld_metres_inspected": float(head["weld_length_m"].sum()),
                "risk_retired_share": float(head["risk_retired_if_inspected"].sum() / total)
                if total > 0
                else 0.0,
                "expected_defects_found": float(
                    head["expected_defects"].sum() * frame.attrs.get("recall", 1.0)
                ),
            }
        )
    return pd.DataFrame(rows)


def plan(
    joints: pd.DataFrame,
    risk: JointRisk,
    detector: Detector,
    capacity_share: float = 0.25,
) -> dict[str, object]:
    """The recommendation at one capacity, and what the alternatives would give."""
    scored = score(joints, risk, detector)
    scored.attrs["recall"] = detector.recall
    take = int(round(capacity_share * len(scored)))
    chosen = order_by(scored, "risk").head(take)
    total_risk = float(scored["risk_retired_if_inspected"].sum())

    curves = pd.concat([coverage_curve(scored, order) for order in ORDERS], ignore_index=True)
    at_capacity = (
        curves.assign(distance=(curves["capacity_share"] - capacity_share).abs())
        .sort_values("distance")
        .groupby("order")
        .first()["risk_retired_share"]
        .to_dict()
    )

    expected_present = float(scored["expected_defects"].sum())
    found = float(chosen["expected_defects"].sum() * detector.recall)

    return {
        "parameters": {
            "defect_rate_per_m": risk.rate_per_m,
            "awkward_factor": risk.awkward_factor,
            "awkward_above": risk.awkward_above,
            "detector_recall": detector.recall,
            "detector_precision": detector.precision,
            "capacity_share": capacity_share,
        },
        "population": {
            "joints": int(len(scored)),
            "weld_length_m": float(scored["weld_length_m"].sum()),
            "expected_defects_present": expected_present,
        },
        "recommendation": {
            "joints_inspected": int(take),
            "weld_metres_inspected": float(chosen["weld_length_m"].sum()),
            "expected_defects_found": found,
            "expected_defects_missed": expected_present - found,
            "risk_retired_share": float(
                chosen["risk_retired_if_inspected"].sum() / total_risk
            )
            if total_risk > 0
            else 0.0,
        },
        "risk_retired_by_order": at_capacity,
        "top_joints": chosen.head(10)[
            [
                "model",
                "name_a",
                "name_b",
                "class_a",
                "class_b",
                "weld_length_m",
                "criticality",
                "defect_probability",
                "risk_retired_if_inspected",
            ]
        ].to_dict("records"),
        "curves": curves.to_dict("records"),
    }


def sensitivity(
    joints: pd.DataFrame,
    detector: Detector,
    rates: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10),
    capacity_share: float = 0.25,
) -> list[dict]:
    """How the plan moves when the one assumed number is varied.

    If the recommended joints change as the rate changes, the recommendation is
    an artefact of the assumption and the report has to say so.
    """
    out = []
    reference = None
    for rate in rates:
        result = plan(joints, JointRisk(rate_per_m=rate), detector, capacity_share)
        chosen = {f"{row['name_a']}|{row['name_b']}" for row in result["top_joints"]}
        reference = reference or chosen
        out.append(
            {
                "defect_rate_per_m": rate,
                "expected_defects_present": result["population"][
                    "expected_defects_present"
                ],
                "expected_defects_found": result["recommendation"][
                    "expected_defects_found"
                ],
                "risk_retired_share": result["recommendation"]["risk_retired_share"],
                "top_ten_unchanged": chosen == reference,
            }
        )
    return out
