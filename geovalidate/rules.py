"""Module 3: Rule engine.

Each rule is a small class with an ID and a ``check`` method that returns a
list of findings.  Thresholds and severities come from ``configs/rules.yaml``
through a profile (see :mod:`geovalidate.config`).
"""

from __future__ import annotations

import numpy as np

from .analyze import MESH_RADIUS_TOLERANCE, Analysis, face_drafts
from .config import load_config, resolve_profile

PASS = "pass"
FAIL = "fail"
NOT_APPLICABLE = "not_applicable"
DISABLED = "disabled"


def _location(analysis: Analysis, faces) -> list | None:
    """Area-weighted centroid of a set of faces."""
    faces = [f for f in faces if 0 <= f < len(analysis.faces)]
    if not faces:
        return None
    c = np.array([analysis.faces[f].centroid for f in faces])
    w = np.array([max(analysis.faces[f].area, 1e-12) for f in faces])
    centre = (c * w[:, None]).sum(axis=0) / w.sum()
    return np.round(centre, 3).tolist()


def _finding(analysis, faces, measured=None, location=None, **detail):
    faces = sorted({int(f) for f in faces})
    return {
        "faces": faces,
        "measured": None if measured is None else float(measured),
        "location": location if location is not None else _location(analysis, faces),
        "detail": detail,
    }


class Rule:
    rule_id: str = ""
    unit: str = ""
    threshold_key: str | None = None
    applies_to = ("brep", "mesh")

    def applicable(self, analysis: Analysis) -> bool:
        return analysis.geometry.source in self.applies_to

    def threshold(self, params):
        return params.get(self.threshold_key) if self.threshold_key else 0

    def check(self, analysis: Analysis, params: dict) -> list:  # pragma: no cover - abstract
        raise NotImplementedError


class ClosedShell(Rule):
    rule_id = "TOPO-001"
    unit = "open edges"

    def check(self, a, p):
        t = a.topology
        if t["boundary_edges"] == 0:
            return []
        return [_finding(a, t["boundary_faces"], t["boundary_edges"])]


class NonManifold(Rule):
    rule_id = "TOPO-002"
    unit = "edges"

    def check(self, a, p):
        t = a.topology
        if t["nonmanifold_edges"] == 0:
            return []
        return [_finding(a, t["nonmanifold_faces"], t["nonmanifold_edges"])]


class SliverFaces(Rule):
    rule_id = "TOPO-004"
    unit = "mm²"
    threshold_key = "min_area_mm2"

    def check(self, a, p):
        lim = float(p["min_area_mm2"])
        bad = [f.index for f in a.faces if f.area < lim]
        if not bad:
            return []
        return [_finding(a, bad, min(a.faces[i].area for i in bad), count=len(bad))]


class NormalOrientation(Rule):
    rule_id = "TOPO-005"
    unit = "faces"

    def check(self, a, p):
        t = a.topology
        out = []
        if not t["winding_consistent"]:
            out.append(_finding(a, t["inconsistent_faces"], len(t["inconsistent_faces"]), kind="inconsistent"))
        if t["inverted"]:
            allf = list(range(len(a.faces)))
            out.append(_finding(a, allf, len(allf), kind="inverted"))
        return out


class TinyEdges(Rule):
    rule_id = "TOPO-006"
    unit = "mm"
    threshold_key = "min_length_mm"
    applies_to = ("brep",)

    def check(self, a, p):
        lim = float(p["min_length_mm"])
        bad = [e for e in a.edges if e["length"] < lim]
        if not bad:
            return []
        faces = sorted({f for e in bad for f in e["faces"]})
        return [_finding(a, faces, min(e["length"] for e in bad), count=len(bad))]


class MinWallThickness(Rule):
    rule_id = "DFM-101"
    unit = "mm"
    threshold_key = "min_thickness_mm"

    def check(self, a, p):
        lim = float(p["min_thickness_mm"])
        bad = [f for f in a.faces if np.isfinite(f.thickness) and f.thickness < lim]
        if not bad:
            return []
        thinnest = min(bad, key=lambda f: f.thickness)
        return [_finding(
            a,
            [f.index for f in bad],
            thinnest.thickness,
            location=[round(x, 3) for x in thinnest.centroid],
            thinnest_face=thinnest.index,
        )]


class MinDraft(Rule):
    rule_id = "DFM-102"
    unit = "deg"
    threshold_key = "min_draft_deg"

    def check(self, a, p):
        lim = float(p["min_draft_deg"])
        pull = tuple(float(x) for x in p.get("pull_direction", (0, 0, 1)))
        if np.allclose(pull, a.pull_direction):
            per_face = np.array([f.draft_deg for f in a.faces])
            unc = np.array([f.draft_uncertainty for f in a.faces])
        else:
            _, per_face, unc = face_drafts(a.geometry, [f.type for f in a.faces], a.fits, pull)
        # estimated (mesh) drafts are only reported when clearly below the limit
        bad = [i for i, d in enumerate(per_face) if d < lim - unc[i]]
        if not bad:
            return []
        worst = int(min(bad, key=lambda i: per_face[i]))
        return [_finding(a, bad, float(per_face[worst]), pull_direction=list(pull), worst_face=worst)]


class HoleEdgeDistance(Rule):
    rule_id = "DFM-103"
    unit = "× diameter"
    threshold_key = "min_edge_distance_ratio"

    def check(self, a, p):
        lim = float(p["min_edge_distance_ratio"])
        out = []
        for h in a.holes:
            if np.isfinite(h.edge_ratio) and h.edge_ratio < lim:
                out.append(_finding(
                    a, h.faces, h.edge_ratio, location=[round(x, 3) for x in h.center],
                    diameter_mm=round(h.diameter, 3), edge_distance_mm=round(h.edge_distance, 3),
                    required_mm=round(lim * h.diameter, 3),
                ))
        return out


class InternalCornerRadius(Rule):
    rule_id = "DFM-104"
    unit = "mm"
    threshold_key = "min_radius_mm"

    def check(self, a, p):
        lim = float(p["min_radius_mm"])
        hole_faces = {f.index for f in a.faces if f.is_hole}
        faces, radii, sharp_edges = set(), [], 0
        locs = []
        for pr in a.face_pairs:
            if pr["concave"] and pr["sharp"] and pr["a"] not in hole_faces and pr["b"] not in hole_faces:
                faces.update((pr["a"], pr["b"]))
                radii.append(0.0)
                sharp_edges += 1
                locs.append(pr["midpoint"])
        small_fillets = 0
        for f in a.faces:
            if (
                f.type != "plane"
                and f.concave
                and not f.is_hole
                and not f.full_revolution
                and np.isfinite(f.radius)
                and f.radius < lim
            ):
                faces.add(f.index)
                radii.append(f.radius)
                small_fillets += 1
                locs.append(f.centroid)
        # meshes: gradually turning creases (fillets tessellated into facets)
        for cr in a.creases:
            if cr["radius"] < lim * (1 - MESH_RADIUS_TOLERANCE) and not (set(cr["faces"]) <= faces):
                faces.update(cr["faces"])
                radii.append(cr["radius"])
                small_fillets += 1
                locs.append(cr["midpoint"])
        if not faces:
            return []
        loc = np.round(np.mean(np.array(locs), axis=0), 3).tolist()
        return [_finding(a, faces, min(radii), location=loc, sharp_edges=sharp_edges, small_fillets=small_fillets)]


class HoleDepthRatio(Rule):
    rule_id = "DFM-105"
    unit = "depth : diameter"
    threshold_key = "max_ratio"

    def check(self, a, p):
        lim = float(p["max_ratio"])
        out = []
        for h in a.holes:
            if np.isfinite(h.depth_ratio) and h.depth_ratio > lim:
                out.append(_finding(
                    a, h.faces, h.depth_ratio, location=[round(x, 3) for x in h.center],
                    diameter_mm=round(h.diameter, 3), depth_mm=round(h.depth, 3),
                ))
        return out


RULES: dict[str, Rule] = {
    r.rule_id: r
    for r in [
        ClosedShell(),
        NonManifold(),
        SliverFaces(),
        NormalOrientation(),
        TinyEdges(),
        MinWallThickness(),
        MinDraft(),
        HoleEdgeDistance(),
        InternalCornerRadius(),
        HoleDepthRatio(),
    ]
}


def run_rules(analysis: Analysis, profile: str | None = None, config: dict | None = None) -> list:
    """Run every configured rule; returns one result dict per rule."""
    cfg = config or load_config()
    effective = resolve_profile(cfg, profile)
    results = []
    for rid, params in effective.items():
        rule = RULES.get(rid)
        base = {
            "rule_id": rid,
            "name": params.get("name", rid),
            "category": params.get("category", ""),
            "defect_type": params.get("defect_type", ""),
            "severity": params["severity"],
            "unit": rule.unit if rule else "",
            "threshold": None,
            "findings": [],
        }
        if rule is None:
            results.append({**base, "status": NOT_APPLICABLE, "passed": None, "note": "no implementation"})
            continue
        base["threshold"] = rule.threshold(params)
        if not params.get("enabled", True):
            results.append({**base, "status": DISABLED, "passed": None})
            continue
        if not rule.applicable(analysis):
            results.append({**base, "status": NOT_APPLICABLE, "passed": None,
                            "note": f"needs {' or '.join(rule.applies_to)} input"})
            continue
        findings = rule.check(analysis, params)
        status = FAIL if findings else PASS
        results.append({**base, "status": status, "passed": not findings, "findings": findings})
    return results


def failed_rules(results: list) -> list[str]:
    return [r["rule_id"] for r in results if r["status"] == FAIL]
