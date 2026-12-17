"""Rule engine on small hand-made shapes with known answers."""

import cadquery as cq
import pytest

from conftest import failed, status
from geovalidate.analyze import analyze
from geovalidate.ingest import from_shape
from geovalidate.rules import run_rules


def check(shape, profile=None):
    return run_rules(analyze(from_shape(shape, heal=False)), profile=profile)


def drafted_block(length=60, width=40, height=10, draft=2.0, fillet=1.0):
    """A block whose side walls are drafted for a +Z pull."""
    sk = cq.Sketch().rect(length, width).vertices().fillet(3.0)
    body = cq.Workplane("XY").placeSketch(sk).extrude(height, taper=draft)
    if fillet:
        body = body.faces(">Z").edges().fillet(fillet)
    return body.val()


def test_valid_block_passes_every_rule():
    res = check(drafted_block())
    assert failed(res) == []


def test_thin_plate_fails_wall_thickness():
    res = check(drafted_block(height=1.0, fillet=0))
    assert status(res, "DFM-101") == "fail"
    finding = next(r for r in res if r["rule_id"] == "DFM-101")["findings"][0]
    assert finding["measured"] == pytest.approx(1.0, abs=0.05)


def test_vertical_walls_fail_draft():
    res = check(drafted_block(draft=0.0))
    assert status(res, "DFM-102") == "fail"


def test_draft_rule_disabled_for_cnc():
    res = check(drafted_block(draft=0.0), profile="cnc_machining")
    assert status(res, "DFM-102") == "disabled"


def test_hole_near_edge():
    body = cq.Workplane("XY").placeSketch(cq.Sketch().rect(60, 40).vertices().fillet(3.0)).extrude(8, taper=2)
    # a 6 mm hole whose centre is 7 mm from the edge (ratio 1.17 < 2)
    near = body.faces(">Z").workplane().center(-23, 0).hole(6.0).val()
    res = check(near)
    assert status(res, "DFM-103") == "fail"
    measured = next(r for r in res if r["rule_id"] == "DFM-103")["findings"][0]["measured"]
    assert measured == pytest.approx(7.0 / 6.0, abs=0.1)
    # the same hole in the middle passes
    mid = body.faces(">Z").workplane().hole(6.0).val()
    assert status(check(mid), "DFM-103") == "pass"


def test_sharp_internal_corner_and_fillet():
    base = cq.Workplane("XY").box(60, 40, 5, centered=(True, True, False))
    wall = cq.Workplane("XY").box(5, 40, 30, centered=(True, True, False)).translate((-27.5, 0, 0))
    sharp = base.union(wall)
    assert status(check(sharp.val(), profile="3d_printing"), "DFM-104") == "fail"
    inner = sharp.edges("|Y").edges(cq.selectors.BoxSelector((-26, -30, 4), (-24, 30, 6)))
    filleted = sharp.newObject(inner.vals()).fillet(2.0)
    assert status(check(filleted.val(), profile="3d_printing"), "DFM-104") == "pass"


def test_open_shell_is_critical():
    from training.inject_defects import remove_face

    shape = drafted_block()
    res = check(remove_face(shape, 0))
    r = next(r for r in res if r["rule_id"] == "TOPO-001")
    assert r["status"] == "fail" and r["severity"] == "Critical"
