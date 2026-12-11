"""Everything the project claims, written to ``reports`` as JSON.

The README is generated from these files, so no sentence in it can drift away
from the numbers the code produced.
"""

from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import pandas as pd

from . import dataset, evaluate, ifc_twin, plan, sources

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
EXPORTS = ROOT / "exports"

#: Share of the joints the shop can inspect in the window the plan covers.
CAPACITY_SHARE = 0.25


def write(name: str, payload: object) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def data_report() -> dict:
    table = dataset.table()
    return {
        "generated": date.today().isoformat(),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "sources": [
            {
                "name": s.name,
                "url": s.url,
                "publisher": s.publisher,
                "licence": s.licence,
                "note": s.note,
            }
            for s in sources.SOURCES
        ],
        "boxes": int(len(table)),
        "boxes_by_class": table["label"].value_counts().to_dict(),
        "images": int(table["file"].nunique()),
        "source_photographs": int(table["source"].nunique()),
        "published_split": table["published_split"].value_counts().to_dict(),
        "leak_check": dataset.leak_report(table),
    }


def twin_report(joints: pd.DataFrame) -> dict:
    return {
        "method": (
            "Weldable members are read from the IFC with IfcOpenShell and their "
            "world-aligned extents taken from the geometry. Neither reference model "
            "states its connections, so joints are inferred where two solids come "
            f"within {ifc_twin.GAP} m; the weld is taken to run round the rectangle "
            "where they meet."
        ),
        "criticality": (
            "A stated ranking by IFC class, raised where both members carry many "
            "joints. It is not a structural analysis and a company deployment would "
            "take it from the design engineer."
        ),
        **ifc_twin.summary(joints),
    }


def run(capacity_share: float = CAPACITY_SHARE) -> dict:
    """Produce every report file and return a short digest."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    EXPORTS.mkdir(parents=True, exist_ok=True)

    data = data_report()
    write("data.json", data)

    vision = evaluate.run()

    joints = ifc_twin.joints()
    twin = twin_report(joints)
    write("twin.json", twin)

    detector = plan.Detector.from_report(vision)
    risk = plan.JointRisk()
    opportunity = plan.plan(joints, risk, detector, capacity_share=capacity_share)
    opportunity["sensitivity"] = plan.sensitivity(
        joints, detector, capacity_share=capacity_share
    )
    opportunity["what_the_ordering_buys"] = {
        "over_random": opportunity["risk_retired_by_order"]["risk"]
        - opportunity["risk_retired_by_order"]["as_modelled"],
        "over_longest_weld_first": opportunity["risk_retired_by_order"]["risk"]
        - opportunity["risk_retired_by_order"]["longest_weld"],
    }
    write("plan.json", opportunity)

    joints.to_csv(EXPORTS / "joints.csv", index=False)
    pd.DataFrame(opportunity["curves"]).to_csv(EXPORTS / "coverage_curves.csv", index=False)
    pd.DataFrame(vision["selection"]["scores"]).to_csv(
        EXPORTS / "method_scores.csv", index=False
    )

    return {
        "data": data,
        "vision": vision,
        "twin": twin,
        "plan": opportunity,
    }
