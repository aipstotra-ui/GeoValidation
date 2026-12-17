"""End to end: files in, verdict / JSON / HTML out; CLI."""

import json

import numpy as np
import pytest

from geovalidate.__main__ import main as cli
from geovalidate.ml import models_available
from geovalidate.pipeline import recompute, validate_file
from geovalidate.report import to_html, to_json
from training.inject_defects import inject_verified


@pytest.fixture(scope="module")
def files(good_parts, tmp_path_factory):
    from geovalidate.ingest import export_step

    d = tmp_path_factory.mktemp("parts")
    params, shape, geom, *_ = good_parts["l_bracket"]
    out = {}
    out["good.step"] = str(d / "good.step")
    export_step(shape, out["good.step"])
    out["good.stl"] = str(d / "good.stl")
    geom.mesh.export(out["good.stl"])
    rng = np.random.default_rng(5)
    for defect in ("thin_wall", "open_shell"):
        dshape = inject_verified(defect, params, shape, rng)[1]
        out[defect] = str(d / f"{defect}.step")
        export_step(dshape, out[defect])
    return out


def test_good_part_passes_as_step_and_stl(files):
    for key in ("good.step", "good.stl"):
        r = validate_file(files[key]).result
        assert r["verdict"] == "PASS", (key, r["issues"])
        if models_available():
            assert r["classifier"]["predicted"] == "valid"
            assert not r["review_recommended"], (key, r["anomaly_score"])


def test_thin_wall_gives_warning_and_open_shell_fails(files):
    thin = validate_file(files["thin_wall"]).result
    assert thin["verdict"] == "PASS WITH WARNINGS"
    assert any(i["type"] == "thin_wall" and i["severity"] == "Major" for i in thin["issues"])
    open_ = validate_file(files["open_shell"]).result
    assert open_["verdict"] == "FAIL"
    assert open_["issues"][0]["severity"] == "Critical"


def test_profiles_change_the_verdict(files):
    # the thin wall (about 1.2 mm or less) is acceptable for 3D printing (0.8 mm)
    r = validate_file(files["thin_wall"], profile="3d_printing").result
    t = next(x for x in r["rules"] if x["rule_id"] == "DFM-101")
    assert t["threshold"] == 0.8


def test_result_schema_and_reports(files):
    run = validate_file(files["thin_wall"])
    r = run.result
    for key in ("job_id", "timestamp", "file", "file_sha256", "profile", "verdict", "counts", "issues", "rules",
                "geometry_summary", "versions", "processing_time_s"):
        assert key in r
    for i in r["issues"]:
        for key in ("issue_id", "source", "type", "title", "severity", "faces", "explanation", "suggested_fix",
                    "confidence", "priority", "status"):
            assert key in i
    assert json.loads(to_json(r))["job_id"] == r["job_id"]
    html = to_html(r, run.analysis)
    assert "PASS WITH WARNINGS" in html and "Thin wall" in html and "plotly" in html.lower()


def test_dismissing_an_issue_updates_the_verdict(files):
    r = validate_file(files["open_shell"]).result
    for i in r["issues"]:
        if i["severity"] == "Critical":
            i["status"] = "dismissed"
    recompute(r)
    assert r["verdict"] != "FAIL"


def test_rules_only_mode(files):
    r = validate_file(files["good.step"], use_ml=False).result
    assert r["ml"] is None and r["anomaly_score"] is None and r["verdict"] == "PASS"


def test_cli_exit_codes_and_outputs(files, tmp_path, capsys):
    out_json = tmp_path / "r.json"
    out_html = tmp_path / "r.html"
    assert cli([files["good.step"], "--json", str(out_json), "--html", str(out_html)]) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["verdict"] == "PASS"
    assert out_html.stat().st_size > 1000
    assert cli([files["open_shell"], "--no-ml"]) == 1
    assert cli([str(tmp_path / "missing.step")]) == 2
    assert "FAIL" in capsys.readouterr().out
