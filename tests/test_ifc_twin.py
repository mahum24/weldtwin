import numpy as np
import pandas as pd

from weldtwin import ifc_twin


def _element(name, lower, upper, ifc_class="IfcBeam"):
    return ifc_twin.Element(
        guid=name,
        name=name,
        ifc_class=ifc_class,
        model="test",
        lower=np.array(lower, dtype=float),
        upper=np.array(upper, dtype=float),
        volume=1.0,
    )


def test_touching_boxes_have_no_gap():
    a = _element("a", [0, 0, 0], [1, 1, 1])
    b = _element("b", [1, 0, 0], [2, 1, 1])
    gap, overlap = ifc_twin._gap_and_overlap(a, b)
    assert gap == 0.0
    assert overlap[1] == 1.0 and overlap[2] == 1.0


def test_separated_boxes_report_their_distance():
    a = _element("a", [0, 0, 0], [1, 1, 1])
    b = _element("b", [4, 0, 0], [5, 1, 1])
    gap, _ = ifc_twin._gap_and_overlap(a, b)
    assert np.isclose(gap, 3.0)


def test_weld_length_is_the_perimeter_of_the_contact_face():
    a = _element("a", [0, 0, 0], [1, 2, 3])
    b = _element("b", [1, 0, 0], [2, 2, 3])
    _, overlap = ifc_twin._gap_and_overlap(a, b)
    assert np.isclose(ifc_twin.weld_length(a, b, overlap), 2 * (3 + 2))


def test_weld_length_falls_back_when_members_barely_overlap():
    a = _element("a", [0, 0, 0], [1, 1, 1])
    b = _element("b", [1, 0, 1], [2, 1, 2])
    _, overlap = ifc_twin._gap_and_overlap(a, b)
    assert ifc_twin.weld_length(a, b, overlap) > 0


def test_class_criticality_puts_columns_above_railings():
    assert ifc_twin.CLASS_CRITICALITY["IfcColumn"] > ifc_twin.CLASS_CRITICALITY["IfcBeam"]
    assert ifc_twin.CLASS_CRITICALITY["IfcBeam"] > ifc_twin.CLASS_CRITICALITY["IfcRailing"]


def test_summary_of_an_empty_model_does_not_raise():
    assert ifc_twin.summary(pd.DataFrame()) == {"joints": 0}
