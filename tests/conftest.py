"""Shared fixtures.  Parts are generated once per test session."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FAMILIES = ["plate", "l_bracket", "box"]


def status(results: list, rule_id: str) -> str:
    return next(r["status"] for r in results if r["rule_id"] == rule_id)


def failed(results: list) -> list:
    return [r["rule_id"] for r in results if r["status"] == "fail"]


@pytest.fixture(scope="session")
def good_parts():
    """One valid part per family: {family: (params, shape, geom, analysis, results)}."""
    from training.generate_parts import generate_good_part

    return {fam: generate_good_part(fam, np.random.default_rng([2024, k])) for k, fam in enumerate(FAMILIES)}


@pytest.fixture
def tmp_step(tmp_path):
    """Write a CadQuery shape to a STEP file in a temp folder; returns the path."""
    from geovalidate.ingest import export_step

    def _write(shape, name="part.step"):
        path = str(tmp_path / name)
        export_step(shape, path)
        return path

    return _write
