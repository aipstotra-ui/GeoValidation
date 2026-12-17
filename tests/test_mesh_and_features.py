import numpy as np
import pytest
import trimesh

from conftest import failed, status
from geovalidate.analyze import analyze
from geovalidate.features import FEATURE_NAMES, extract_features, feature_vector
from geovalidate.ingest import from_mesh, load_file
from geovalidate.rules import run_rules


def test_features_are_complete_and_finite(good_parts):
    for fam, (_p, _s, geom, ana, _r) in good_parts.items():
        for a in (ana, analyze(from_mesh(geom.mesh.copy()))):
            f = extract_features(a)
            assert list(f) == FEATURE_NAMES
            v = feature_vector(f)
            assert v.shape == (len(FEATURE_NAMES),) and np.all(np.isfinite(v)), fam
        assert extract_features(ana)["input_is_mesh"] == 0.0


def test_stl_and_obj_files_load(good_parts, tmp_path):
    geom = good_parts["plate"][2]
    for ext in ("stl", "obj"):
        path = tmp_path / f"plate.{ext}"
        geom.mesh.export(path)
        g = load_file(str(path))
        assert g.source == "mesh"
        assert failed(run_rules(analyze(g))) == []


def test_mesh_repair_merges_duplicate_vertices():
    box = trimesh.creation.box(extents=(20, 20, 20))
    # unshare every vertex (as in a raw STL) - ingestion must weld them again
    soup = trimesh.Trimesh(vertices=box.vertices[box.faces].reshape(-1, 3),
                           faces=np.arange(len(box.faces) * 3).reshape(-1, 3), process=False)
    g = from_mesh(soup)
    assert len(g.mesh.vertices) == 8
    a = analyze(g)
    assert a.topology["watertight"]


def test_open_mesh_fails_closed_shell():
    box = trimesh.creation.box(extents=(20, 20, 20))
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[2:], process=False)
    res = run_rules(analyze(from_mesh(open_box)))
    assert status(res, "TOPO-001") == "fail"


def test_inverted_mesh_is_flagged():
    box = trimesh.creation.box(extents=(20, 20, 20))
    inv = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:, ::-1], process=False)
    res = run_rules(analyze(from_mesh(inv)))
    assert status(res, "TOPO-005") == "fail"


def test_mesh_draft_uses_fitted_surfaces(good_parts):
    """Coarse STL facets must not create false 'missing draft' findings."""
    geom = good_parts["l_bracket"][2]
    a = analyze(from_mesh(geom.mesh.copy()))
    assert a.fits, "curved regions should be fitted as cylinders / cones"
    assert status(run_rules(a), "DFM-102") == "pass"
    holes_brep = len(good_parts["l_bracket"][3].holes)
    assert len(a.holes) == holes_brep
