"""Module 4: Feature extraction.

Turns an :class:`~geovalidate.analyze.Analysis` into a fixed-length global
feature vector used by the part classifier and the anomaly detector.

All features are independent of the rule profile (fixed mm / degree
thresholds), and missing values are replaced by documented sentinels so that
models without NaN support can use them directly.
"""

from __future__ import annotations

import numpy as np

from .analyze import Analysis

CAP_RATIO = 10.0  # sentinel / cap for "no hole" edge ratios and "no fillet" radii

FEATURE_NAMES = [
    # size and shape
    "bbox_max", "bbox_mid", "bbox_min", "aspect_mid", "aspect_min",
    "log_volume", "log_area", "volume_area_ratio", "fill_ratio", "area_ratio",
    # topology and counts
    "n_faces", "n_edges", "n_vertices", "n_bodies", "n_shells", "n_solids",
    "boundary_edges", "nonmanifold_edges", "watertight", "winding_consistent", "inverted",
    # face types
    "frac_plane", "frac_cylinder", "frac_cone", "frac_torus", "frac_sphere", "frac_freeform",
    "area_frac_plane", "area_frac_curved",
    # face areas
    "face_area_min_rel", "face_area_cv", "log_face_area_min",
    # wall thickness
    "thk_min", "thk_p5", "thk_p25", "thk_median", "thk_mean", "thk_std", "thk_min_over_median",
    "frac_thk_lt_1_0", "frac_thk_lt_1_5", "frac_thk_lt_2_0", "thk_coverage",
    # draft (pull +Z)
    "draft_min", "area_frac_draft_lt_0_5", "area_frac_draft_lt_1", "area_frac_draft_lt_2", "wall_draft_mean",
    # edges and corners
    "n_sharp_concave", "len_sharp_concave_rel", "n_sharp_convex", "n_concave_fillets", "min_concave_radius",
    "dihedral_mean", "dihedral_std",
    "edge_len_min", "edge_len_mean", "edge_len_cv",
    # holes
    "n_holes", "hole_d_min", "hole_d_max", "hole_edge_ratio_min", "hole_depth_ratio_max",
    # healing and input type
    "healing_actions", "input_is_mesh",
]


def _safe(x, default=0.0) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float(default)
    return x if np.isfinite(x) else float(default)


def extract_features(a: Analysis) -> dict:
    """Global feature vector as an ordered dict (see FEATURE_NAMES)."""
    g = a.global_props
    t = a.topology
    mesh = a.mesh
    dims = np.sort(np.asarray(g["bbox_dims"], dtype=float))[::-1]
    dmax = max(dims[0], 1e-9)
    vol = max(g["volume_mm3"], 0.0)
    area = max(g["area_mm2"], 1e-12)
    bbox_vol = max(float(np.prod(dims)), 1e-12)
    bbox_area = max(2 * (dims[0] * dims[1] + dims[1] * dims[2] + dims[0] * dims[2]), 1e-12)
    diag = max(g["diagonal_mm"], 1e-9)

    f = {}
    f["bbox_max"], f["bbox_mid"], f["bbox_min"] = (float(x) for x in dims)
    f["aspect_mid"] = dims[1] / dmax
    f["aspect_min"] = dims[2] / dmax
    f["log_volume"] = float(np.log1p(vol))
    f["log_area"] = float(np.log1p(area))
    f["volume_area_ratio"] = vol / area
    f["fill_ratio"] = vol / bbox_vol
    f["area_ratio"] = area / bbox_area

    f["n_faces"] = g["faces"]
    f["n_edges"] = g["edges"]
    f["n_vertices"] = g["vertices"]
    f["n_bodies"] = t["bodies"]
    f["n_shells"] = g["shells"]
    f["n_solids"] = g["solids"]
    f["boundary_edges"] = t["boundary_edges"]
    f["nonmanifold_edges"] = t["nonmanifold_edges"]
    f["watertight"] = int(t["watertight"])
    f["winding_consistent"] = int(t["winding_consistent"])
    f["inverted"] = int(t["inverted"])

    nf = max(len(a.faces), 1)
    types = [fc.type for fc in a.faces]
    areas = np.array([fc.area for fc in a.faces], dtype=float)
    f["frac_plane"] = types.count("plane") / nf
    f["frac_cylinder"] = types.count("cylinder") / nf
    f["frac_cone"] = types.count("cone") / nf
    f["frac_torus"] = types.count("torus") / nf
    f["frac_sphere"] = types.count("sphere") / nf
    f["frac_freeform"] = 1.0 - (f["frac_plane"] + f["frac_cylinder"] + f["frac_cone"] + f["frac_torus"] + f["frac_sphere"])
    total_face_area = max(areas.sum(), 1e-12)
    plane_area = sum(fc.area for fc in a.faces if fc.type == "plane")
    f["area_frac_plane"] = plane_area / total_face_area
    f["area_frac_curved"] = 1.0 - f["area_frac_plane"]

    med_area = float(np.median(areas)) if len(areas) else 1.0
    f["face_area_min_rel"] = float(areas.min() / med_area) if len(areas) and med_area > 0 else 0.0
    f["face_area_cv"] = float(areas.std() / areas.mean()) if len(areas) and areas.mean() > 0 else 0.0
    f["log_face_area_min"] = float(np.log10(max(areas.min(), 1e-9))) if len(areas) else 0.0

    vals = np.asarray(a.thickness_samples.get("values", []), dtype=float)
    vals = vals[np.isfinite(vals)]
    fallback = f["bbox_min"]
    if len(vals):
        f["thk_min"] = float(vals.min())
        f["thk_p5"] = float(np.percentile(vals, 5))
        f["thk_p25"] = float(np.percentile(vals, 25))
        f["thk_median"] = float(np.median(vals))
        f["thk_mean"] = float(vals.mean())
        f["thk_std"] = float(vals.std())
        f["thk_min_over_median"] = f["thk_min"] / max(f["thk_median"], 1e-9)
        f["frac_thk_lt_1_0"] = float((vals < 1.0).mean())
        f["frac_thk_lt_1_5"] = float((vals < 1.5).mean())
        f["frac_thk_lt_2_0"] = float((vals < 2.0).mean())
    else:
        for k in ("thk_min", "thk_p5", "thk_p25", "thk_median", "thk_mean"):
            f[k] = fallback
        f["thk_std"] = 0.0
        f["thk_min_over_median"] = 1.0
        f["frac_thk_lt_1_0"] = f["frac_thk_lt_1_5"] = f["frac_thk_lt_2_0"] = 0.0
    n_cast = int(a.thickness_samples.get("n_cast", 0))
    f["thk_coverage"] = len(vals) / n_cast if n_cast else 0.0

    td = np.asarray(a.tri_draft_deg, dtype=float)
    ta = mesh.area_faces
    tot = max(float(ta.sum()), 1e-12)
    f["draft_min"] = float(td.min()) if len(td) else 90.0
    f["area_frac_draft_lt_0_5"] = float(ta[td < 0.5].sum() / tot)
    f["area_frac_draft_lt_1"] = float(ta[td < 1.0].sum() / tot)
    f["area_frac_draft_lt_2"] = float(ta[td < 2.0].sum() / tot)
    walls = td < 45.0
    f["wall_draft_mean"] = float(np.average(td[walls], weights=ta[walls])) if walls.any() and ta[walls].sum() > 0 else 45.0

    hole_faces = {fc.index for fc in a.faces if fc.is_hole}
    sharp_concave = [p for p in a.face_pairs if p["concave"] and p["sharp"]
                     and p["a"] not in hole_faces and p["b"] not in hole_faces]
    f["n_sharp_concave"] = len(sharp_concave)
    f["len_sharp_concave_rel"] = float(sum(p["length"] for p in sharp_concave) / diag)
    f["n_sharp_convex"] = sum(1 for p in a.face_pairs if (not p["concave"]) and p["sharp"])
    fillets = [fc for fc in a.faces if fc.type != "plane"
               and fc.concave and not fc.is_hole and not fc.full_revolution and np.isfinite(fc.radius)]
    f["n_concave_fillets"] = len(fillets)
    f["min_concave_radius"] = min([CAP_RATIO] + [min(fc.radius, CAP_RATIO) for fc in fillets])
    if a.face_pairs:
        ang = np.array([p["angle_deg"] for p in a.face_pairs])
        w = np.array([p["length"] for p in a.face_pairs])
        f["dihedral_mean"] = float(np.average(ang, weights=w)) if w.sum() > 0 else float(ang.mean())
        f["dihedral_std"] = float(ang.std())
    else:
        f["dihedral_mean"] = f["dihedral_std"] = 0.0

    lengths = np.array([e["length"] for e in a.edges], dtype=float)
    if len(lengths):
        f["edge_len_min"] = float(lengths.min())
        f["edge_len_mean"] = float(lengths.mean())
        f["edge_len_cv"] = float(lengths.std() / lengths.mean()) if lengths.mean() > 0 else 0.0
    else:
        f["edge_len_min"] = f["edge_len_mean"] = f["edge_len_cv"] = 0.0

    holes = a.holes
    f["n_holes"] = len(holes)
    if holes:
        ds = [h.diameter for h in holes]
        f["hole_d_min"] = float(min(ds))
        f["hole_d_max"] = float(max(ds))
        ratios = [min(h.edge_ratio, CAP_RATIO) for h in holes if np.isfinite(h.edge_ratio)]
        f["hole_edge_ratio_min"] = float(min(ratios)) if ratios else CAP_RATIO
        f["hole_depth_ratio_max"] = float(max(_safe(h.depth_ratio) for h in holes))
    else:
        f["hole_d_min"] = f["hole_d_max"] = 0.0
        f["hole_edge_ratio_min"] = CAP_RATIO
        f["hole_depth_ratio_max"] = 0.0

    f["healing_actions"] = len(a.geometry.healing_log)
    # B-Rep and bare-mesh inputs describe the same part with different face
    # structure (CAD faces vs. segmented regions), so the models need to know
    f["input_is_mesh"] = 0.0 if a.geometry.source == "brep" else 1.0

    out = {}
    for name in FEATURE_NAMES:
        out[name] = _safe(f.get(name, 0.0))
    return out


def feature_vector(features: dict) -> np.ndarray:
    return np.array([features[n] for n in FEATURE_NAMES], dtype=float)
