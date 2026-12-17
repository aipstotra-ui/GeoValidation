"""Synthetic generator and defect injectors (regression benchmark).

Every generated part must pass every rule, and every injected defect must be
caught by its rule after a STEP round trip and as a bare mesh (STL).  The
seeds are fixed, so a change in detection quality shows up here.
"""

import numpy as np
import pytest

from conftest import FAMILIES, failed, status
from geovalidate import DEFECT_TYPES
from geovalidate.analyze import analyze
from geovalidate.ingest import from_mesh, load_file
from geovalidate.rules import run_rules
from training.generate_parts import generate_good_part
from training.inject_defects import DEFECT_MARGIN, DEFECT_RULE, inject_verified

BENCH_SEEDS = range(4)


@pytest.mark.parametrize("family", FAMILIES)
def test_generated_parts_are_valid(family):
    for seed in BENCH_SEEDS:
        _p, shape, geom, ana, res = generate_good_part(family, np.random.default_rng([7, seed]))
        assert failed(res) == [], (family, seed)
        # and stay valid as a bare mesh
        assert failed(run_rules(analyze(from_mesh(geom.mesh.copy())))) == [], (family, seed, "mesh")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("defect", DEFECT_TYPES)
def test_injected_defects_are_detected(family, defect, tmp_step):
    rule = DEFECT_RULE[defect]
    caught = tried = 0
    for seed in BENCH_SEEDS:
        rng = np.random.default_rng([11, seed])
        params, shape, *_ = generate_good_part(family, rng)
        try:
            _p, dshape, _g, _a, res, info = inject_verified(defect, params, shape, rng)
        except Exception:
            continue  # this part has no room for the defect (e.g. thin plate, no pocket)
        tried += 1
        assert status(res, rule) == "fail"
        assert info["faces"], "the defect must be located on faces"
        if res[0]["category"] and rule.startswith("DFM"):
            r = next(x for x in res if x["rule_id"] == rule)
            assert r["findings"][0]["measured"] <= (1 - DEFECT_MARGIN) * r["threshold"]
        # STEP round trip and STL (mesh) versions are caught as well
        geom = load_file(tmp_step(dshape, f"{family}_{defect}_{seed}.step"))
        assert status(run_rules(analyze(geom)), rule) == "fail", (family, defect, seed, "step")
        assert status(run_rules(analyze(from_mesh(geom.mesh.copy()))), rule) == "fail", (family, defect, seed, "mesh")
        caught += 1
    assert tried >= 2, f"{defect} could be injected into only {tried} {family} parts"
    assert caught == tried
