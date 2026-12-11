"""The structure side: reading IFC and working out where the welds are.

A fabricator's model names members, not welds. Weld joints have to be derived,
and the two reference models used here carry no ``IfcRelConnectsElements`` at
all, so the derivation is geometric: two weldable members whose solids come
within ``GAP`` of each other are treated as joined, and the weld is taken to run
around the rectangle where they meet.

That is an approximation and it is stated as one. Where a company model does
carry explicit connections, ``joints`` uses them instead and says so in the
``evidence`` column, so the share of joints that rest on geometry alone is
visible in the report rather than hidden inside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import sources

#: Largest distance between two solids still treated as a joint, in metres.
#: Reference models are drawn to nominal dimensions, so members that meet are
#: usually exactly coincident; the tolerance covers rounding and fit-up gaps.
GAP = 0.05

#: Classes a steel fabricator welds. Everything else in the model is context.
WELDABLE: tuple[str, ...] = (
    "IfcBeam",
    "IfcColumn",
    "IfcMember",
    "IfcPlate",
    "IfcPile",
)

#: How much a failure at this member would matter, on a 0-1 scale. This is a
#: stated ranking, not a structural analysis: a column losing a weld takes more
#: with it than a railing does. A real deployment would take these from the
#: design engineer.
CLASS_CRITICALITY: dict[str, float] = {
    "IfcColumn": 1.00,
    "IfcPile": 0.95,
    "IfcMember": 0.90,
    "IfcBeam": 0.85,
    "IfcPlate": 0.60,
    "IfcFooting": 0.55,
    "IfcSlab": 0.40,
    "IfcWall": 0.35,
    "IfcRailing": 0.20,
}

DEFAULT_CRITICALITY = 0.30


@dataclass(frozen=True)
class Element:
    guid: str
    name: str
    ifc_class: str
    model: str
    lower: np.ndarray
    upper: np.ndarray
    volume: float

    @property
    def size(self) -> np.ndarray:
        return self.upper - self.lower


def _settings():
    import ifcopenshell.geom as geom

    settings = geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    return settings


def _volume(element) -> float:
    import ifcopenshell.util.element as util

    for name, values in (util.get_psets(element) or {}).items():
        if "NetVolume" in values:
            return float(values["NetVolume"])
        if "GrossVolume" in values:
            return float(values["GrossVolume"])
    return float("nan")


def elements(path: Path, classes: tuple[str, ...] = WELDABLE) -> list[Element]:
    """Every weldable member in one model, with its world-aligned extent."""
    import ifcopenshell
    import ifcopenshell.geom as geom

    model = ifcopenshell.open(str(sources.require(path)))
    settings = _settings()
    out: list[Element] = []
    for ifc_class in classes:
        for product in model.by_type(ifc_class):
            try:
                shape = geom.create_shape(settings, product)
            except Exception:
                continue
            verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
            if verts.size == 0:
                continue
            out.append(
                Element(
                    guid=product.GlobalId,
                    name=(product.Name or "").strip() or product.GlobalId,
                    ifc_class=ifc_class,
                    model=path.stem,
                    lower=verts.min(axis=0),
                    upper=verts.max(axis=0),
                    volume=_volume(product),
                )
            )
    return out


def explicit_connections(path: Path) -> set[frozenset[str]]:
    """Joints the model states outright, if it states any."""
    import ifcopenshell

    model = ifcopenshell.open(str(sources.require(path)))
    pairs: set[frozenset[str]] = set()
    for relation in model.by_type("IfcRelConnectsElements"):
        a, b = relation.RelatingElement, relation.RelatedElement
        if a is not None and b is not None:
            pairs.add(frozenset((a.GlobalId, b.GlobalId)))
    return pairs


def _gap_and_overlap(a: Element, b: Element) -> tuple[float, np.ndarray]:
    """Separation between two boxes, and their overlap on each axis."""
    lower = np.maximum(a.lower, b.lower)
    upper = np.minimum(a.upper, b.upper)
    extent = upper - lower
    separation = np.maximum(-extent, 0.0)
    return float(np.linalg.norm(separation)), np.maximum(extent, 0.0)


def weld_length(a: Element, b: Element, overlap: np.ndarray) -> float:
    """Length of weld around the face where two members meet, in metres.

    The contact face is the overlap on the two axes along which the members
    actually overlap; the weld is taken to run round its perimeter. Where they
    overlap on only one axis the weld is taken as twice that overlap, which is
    the fillet on each side of a plate.
    """
    sides = np.sort(overlap)[::-1]
    positive = sides[sides > 1e-6]
    if len(positive) >= 2:
        return float(2.0 * (positive[0] + positive[1]))
    if len(positive) == 1:
        return float(2.0 * positive[0])
    smaller = min(float(np.sort(a.size)[0]), float(np.sort(b.size)[0]))
    return float(4.0 * smaller)


def joints(paths: list[Path] | None = None, gap: float = GAP) -> pd.DataFrame:
    """Every inferred weld joint across the models, one row per joint."""
    paths = paths or [sources.IFC_DIR / name for name in sources.IFC_FILES]
    rows = []
    for path in paths:
        members = elements(path)
        stated = explicit_connections(path)
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                separation, overlap = _gap_and_overlap(a, b)
                evidence = "stated" if frozenset((a.guid, b.guid)) in stated else "geometry"
                if evidence == "geometry" and separation > gap:
                    continue
                rows.append(
                    {
                        "model": path.stem,
                        "joint": f"{a.guid}|{b.guid}",
                        "guid_a": a.guid,
                        "guid_b": b.guid,
                        "name_a": a.name,
                        "name_b": b.name,
                        "class_a": a.ifc_class,
                        "class_b": b.ifc_class,
                        "evidence": evidence,
                        "gap_m": separation,
                        "weld_length_m": weld_length(a, b, overlap),
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    degree = (
        pd.concat([frame["guid_a"], frame["guid_b"]]).value_counts().rename("degree")
    )
    frame["degree_a"] = frame["guid_a"].map(degree)
    frame["degree_b"] = frame["guid_b"].map(degree)
    frame["class_weight"] = frame[["class_a", "class_b"]].apply(
        lambda r: max(
            CLASS_CRITICALITY.get(r.iloc[0], DEFAULT_CRITICALITY),
            CLASS_CRITICALITY.get(r.iloc[1], DEFAULT_CRITICALITY),
        ),
        axis=1,
    )
    shared = frame[["degree_a", "degree_b"]].min(axis=1)
    frame["criticality"] = frame["class_weight"] * (1.0 + np.log1p(shared))
    frame["criticality"] /= frame["criticality"].max()
    return frame.sort_values("criticality", ascending=False).reset_index(drop=True)


def summary(frame: pd.DataFrame | None = None) -> dict[str, object]:
    """What the twin contains, for the report."""
    frame = joints() if frame is None else frame
    if frame.empty:
        return {"joints": 0}
    members = pd.concat([frame["guid_a"], frame["guid_b"]]).nunique()
    top = frame.nlargest(max(1, len(frame) // 10), "criticality")
    return {
        "models": sorted(frame["model"].unique().tolist()),
        "joints": int(len(frame)),
        "members_joined": int(members),
        "weld_length_m": float(frame["weld_length_m"].sum()),
        "median_joint_length_m": float(frame["weld_length_m"].median()),
        "evidence": frame["evidence"].value_counts().to_dict(),
        "joints_by_class_pair": (
            frame.apply(lambda r: " + ".join(sorted((r["class_a"], r["class_b"]))), axis=1)
            .value_counts()
            .to_dict()
        ),
        "top_decile_share_of_weld_length": float(
            top["weld_length_m"].sum() / frame["weld_length_m"].sum()
        ),
    }
