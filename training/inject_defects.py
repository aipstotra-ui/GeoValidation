"""Module 9: Defect injector.

Takes a good part (its params and solid) and introduces one known defect.
Parameter-level defects regenerate the part with one property changed;
``open_shell`` removes a face from the finished solid.

Every injector returns ``(params, shape, info)`` where ``info`` records the
method and the values used.  :func:`inject_verified` additionally runs the
rule engine and only accepts the part if the rule that measures the defect
fires, so every label is confirmed by an exact measurement.
"""

from __future__ import annotations

import copy
import math

from training.generate_parts import (
    EDGE_RATIO_GOOD,
    GenerationError,
    _box_ceiling_region,
    _r,
    _tan,
    add_box_boss,
    add_plate_pocket,
    build,
)

DEFECT_RULE = {
    "thin_wall": "DFM-101",
    "missing_draft": "DFM-102",
    "hole_near_edge": "DFM-103",
    "sharp_internal_corner": "DFM-104",
    "open_shell": "TOPO-001",
}


DEFECT_MARGIN = 0.10  # injected design-rule defects measure at least 10 % beyond the limit


class NotApplicable(Exception):
    """The defect cannot be injected into this particular part."""


# ---------------------------------------------------------------------------
# thin_wall
# ---------------------------------------------------------------------------

def _thin(rng) -> float:
    return round(_r(rng, 0.6, 1.3), 3)


def thin_wall(params, shape, rng):
    p = copy.deepcopy(params)
    fam = p["family"]
    if fam == "plate":
        options = ["plate"] + (["pocket_floor"] if p["pockets"] or p["thickness"] >= 3.0 else [])
        how = options[int(rng.integers(len(options)))]
        if how == "plate":
            t = _thin(rng)
            p["thickness"] = t
            p["pockets"] = []
            p["edge_fillet"] = 0.0
            # keep the corner radius positive at the top of the thinner plate
            p["corner_r"] = max(p["corner_r"], 1.0 + t * _tan(p["draft_walls"]))
            return p, None, {"method": "thin_plate", "param": {"thickness_mm": t}}
        floor = _thin(rng)
        if p["pockets"]:
            k = int(rng.integers(len(p["pockets"])))
            pk = p["pockets"][k]
            pk["depth"] = p["thickness"] - floor
            pk["floor_r"] = min(pk["floor_r"], max(pk["depth"] - 0.3, 0.0))
            if pk["floor_r"] < 0.5:
                pk["floor_r"] = 0.0 if pk["depth"] < 0.9 else 0.5
        else:
            if add_plate_pocket(rng, p, floor=floor) is None:
                raise NotApplicable("no room for a pocket")
        return p, None, {"method": "thin_pocket_floor", "param": {"floor_mm": floor}}
    if fam == "l_bracket":
        if rng.random() < 0.5:
            t = _thin(rng)
            p["arm_thickness"] = t
            return p, None, {"method": "thin_arm", "param": {"arm_thickness_top_mm": t}}
        t = _thin(rng)
        p["base_thickness"] = t
        return p, None, {"method": "thin_base", "param": {"base_thickness_mm": t}}
    if fam == "box":
        if p["ribs"] and rng.random() < 0.35:
            t = _thin(rng)
            k = int(rng.integers(len(p["ribs"])))
            p["ribs"][k]["t_end"] = t
            return p, None, {"method": "thin_rib", "param": {"rib_end_thickness_mm": t}}
        t = _thin(rng)
        p["wall"] = t
        return p, None, {"method": "thin_shell_wall", "param": {"wall_mm": t}}
    raise NotApplicable(fam)


# ---------------------------------------------------------------------------
# missing_draft
# ---------------------------------------------------------------------------

def missing_draft(params, shape, rng):
    p = copy.deepcopy(params)
    has_holes = bool(p.get("holes")) or bool(p.get("bosses"))
    options = ["all", "walls"] + (["holes"] if has_holes else [])
    how = options[int(rng.integers(len(options)))]
    angle = round(_r(rng, 0.0, 0.6), 3) if rng.random() < 0.6 else 0.0
    if how == "all":
        p["draft_walls"] = p["draft_holes"] = p["draft_features"] = angle
    elif how == "walls":
        p["draft_walls"] = angle
    else:
        p["draft_holes"] = angle
    return p, None, {"method": f"no_draft_{how}", "param": {"draft_deg": angle}}


# ---------------------------------------------------------------------------
# hole_near_edge
# ---------------------------------------------------------------------------

def _hole_clear(x, y, d, holes, skip, pockets=()):
    for i, h in enumerate(holes):
        if i == skip:
            continue
        if math.hypot(x - h["x"], y - h["y"]) < (d + h["d"]) / 2 + max(4.0, 0.9 * max(d, h["d"])):
            return False
    for pk in pockets:
        r = pk["rect"]
        dx = max(r[0] - x, 0, x - r[2])
        dy = max(r[1] - y, 0, y - r[3])
        if math.hypot(dx, dy) < d / 2 + 3.0:
            return False
    return True


def _near_edge_position(rng, d, x0, x1, y0, y1, sides, corner_clear, slack):
    """Pick a centre with distance e (< 2*d) to one side of [x0,x1]x[y0,y1].

    ``slack`` keeps the hole from breaking through the drafted side wall at
    the top/bottom of the part, where wall and hole lean towards each other.
    """
    e_lo = d / 2 + max(0.8, 0.1 * d) + slack
    if e_lo >= 1.7 * d:
        return None
    e = _r(rng, e_lo, 1.7 * d)
    side = sides[int(rng.integers(len(sides)))]
    m = max(EDGE_RATIO_GOOD * d + 0.3, corner_clear + d)
    if side in ("x0", "x1"):
        if y1 - y0 <= 2 * m:
            return None
        y = _r(rng, y0 + m, y1 - m)
        x = x0 + e if side == "x0" else x1 - e
    else:
        if x1 - x0 <= 2 * m:
            return None
        x = _r(rng, x0 + m, x1 - m)
        y = y0 + e if side == "y0" else y1 - e
    return x, y, e, side


def hole_near_edge(params, shape, rng):
    p = copy.deepcopy(params)
    fam = p["family"]
    if fam in ("plate", "l_bracket"):
        if fam == "plate":
            t, tp = p["thickness"], _tan(p["draft_walls"])
            hx, hy = p["length"] / 2 - (t / 2) * tp, p["width"] / 2 - (t / 2) * tp
            box = (-hx, hx, -hy, hy)
            sides = ("x0", "x1", "y0", "y1")
            corner = p["corner_r"]
            slack = t * max(tp, _tan(p["draft_holes"]))
        else:
            tb, tp = p["base_thickness"], _tan(p["draft_walls"])
            hy = p["width"] / 2 - (tb / 2) * tp
            ta0 = p["arm_thickness"] + 2 * p["arm_height"] * tp
            x_free = ta0 - tb * tp + p.get("inner_fillet", 0) + 1.0
            box = (x_free, p["base_length"] - (tb / 2) * tp, -hy, hy)
            sides = ("x1", "y0", "y1")
            corner = 0.0
            slack = tb * max(tp, _tan(p["draft_holes"]))
        holes = p["holes"]
        for _attempt in range(60):
            if holes and rng.random() < 0.8:
                k = int(rng.integers(len(holes)))
                d = holes[k]["d"]
            else:
                k = -1
                d = _r(rng, 3.0, 8.0)
            pos = _near_edge_position(rng, d, *box, sides, corner, slack)
            if pos is None:
                continue
            x, y, e, side = pos
            if fam == "l_bracket" and x - d / 2 < box[0]:
                continue
            if not _hole_clear(x, y, d, holes, k, p.get("pockets", [])):
                continue
            if k >= 0:
                holes[k] = {"x": x, "y": y, "d": d}
            else:
                holes.append({"x": x, "y": y, "d": d})
            return p, None, {"method": "move_hole" if k >= 0 else "add_hole",
                             "param": {"diameter_mm": round(d, 3), "edge_distance_mm": round(e, 3),
                                       "edge_ratio": round(e / d, 3), "side": side}}
        raise NotApplicable("no position for a near-edge hole")
    if fam == "box":
        if not p["bosses"]:
            if add_box_boss(rng, p) is None:
                raise NotApplicable("no room for a boss")
        k = int(rng.integers(len(p["bosses"])))
        b = p["bosses"][k]
        d, hd = b["hole_d"], b["hole_depth"]
        tp, th = _tan(p["draft_features"]), _tan(p["draft_holes"])
        e_min = d / 2 + (hd / 2) * (tp + th) + 0.6
        e_max = 1.7 * d
        if e_min >= e_max:
            raise NotApplicable("boss hole cannot be near the edge")
        e = _r(rng, e_min, e_max)
        b["r_end"] = e - (hd / 2) * tp  # boss radius at the hole's mid-depth equals e
        return p, None, {"method": "thin_boss", "param": {"diameter_mm": round(d, 3),
                                                          "edge_distance_mm": round(e, 3),
                                                          "edge_ratio": round(e / d, 3)}}
    raise NotApplicable(fam)


# ---------------------------------------------------------------------------
# sharp_internal_corner
# ---------------------------------------------------------------------------

def sharp_internal_corner(params, shape, rng):
    p = copy.deepcopy(params)
    fam = p["family"]
    small = round(_r(rng, 0.1, 0.4), 3)
    if fam == "plate":
        if not p["pockets"]:
            if p["thickness"] < 3.0 or add_plate_pocket(rng, p) is None:
                raise NotApplicable("plate has no room for a pocket")
        k = int(rng.integers(len(p["pockets"])))
        pk = p["pockets"][k]
        how = ["corners", "floor", "both"][int(rng.integers(3))]
        if how in ("corners", "both"):
            pk["corner_r"] = 0.0
        if how in ("floor", "both"):
            pk["floor_r"] = 0.0
        return p, None, {"method": f"sharp_pocket_{how}", "param": {"radius_mm": 0.0}}
    if fam == "l_bracket":
        if rng.random() < 0.6:
            p["inner_fillet"] = 0.0
            return p, None, {"method": "no_inner_fillet", "param": {"radius_mm": 0.0}}
        p["inner_fillet"] = small
        return p, None, {"method": "small_inner_fillet", "param": {"radius_mm": small}}
    if fam == "box":
        options = ["shell_corners", "small_top_radius"]
        if p["bosses"] or p["ribs"]:
            options.append("feature_base")
        how = options[int(rng.integers(len(options)))]
        if how == "shell_corners":
            p["top_r"] = 0.0
            p["vertical_r"] = 0.0
            return p, None, {"method": "sharp_shell_corners", "param": {"radius_mm": 0.0}}
        if how == "small_top_radius":
            p["top_r"] = p["wall"] + small
            # the ceiling region grows; existing features stay inside it
            _box_ceiling_region(p)
            return p, None, {"method": "small_inner_top_radius", "param": {"radius_mm": small}}
        for f in p["bosses"] + p["ribs"]:
            f["base_fillet"] = 0.0
        return p, None, {"method": "unfilleted_feature_base", "param": {"radius_mm": 0.0}}
    raise NotApplicable(fam)


# ---------------------------------------------------------------------------
# open_shell
# ---------------------------------------------------------------------------

def remove_face(shape, index: int):
    """Return an open shell made of all faces of ``shape`` except one."""
    import cadquery as cq
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shell

    faces = shape.Faces()
    builder = BRep_Builder()
    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for i, f in enumerate(faces):
        if i != index:
            builder.Add(shell, f.wrapped)
    return cq.Shell(shell)


def open_shell(params, shape, rng):
    if shape is None:
        shape = build(params)
    n = len(shape.Faces())
    if n < 2:
        raise NotApplicable("too few faces")
    k = int(rng.integers(n))
    face = shape.Faces()[k]
    return copy.deepcopy(params), remove_face(shape, k), {
        "method": "remove_face",
        "param": {"removed_face": k, "removed_face_type": face.geomType().lower(),
                  "removed_area_mm2": round(float(face.Area()), 3)},
    }


INJECTORS = {
    "thin_wall": thin_wall,
    "missing_draft": missing_draft,
    "hole_near_edge": hole_near_edge,
    "sharp_internal_corner": sharp_internal_corner,
    "open_shell": open_shell,
}


def inject(defect: str, params: dict, shape, rng):
    """Apply one defect; returns (params, shape, info). May raise NotApplicable/GenerationError."""
    new_params, new_shape, info = INJECTORS[defect](params, shape, rng)
    if new_shape is None:
        new_shape = build(new_params)
    info = {"type": defect, **info}
    return new_params, new_shape, info


def inject_verified(defect: str, params: dict, shape, rng, max_tries: int = 6, profile: str | None = None):
    """Inject a defect and confirm it with the matching rule.

    Returns (params, shape, geometry, analysis, rule_results, info).
    """
    from geovalidate.analyze import analyze
    from geovalidate.ingest import from_shape
    from geovalidate.rules import run_rules

    target = DEFECT_RULE[defect]
    last = None
    for _ in range(max_tries):
        try:
            new_params, new_shape, info = inject(defect, params, shape, rng)
        except (NotApplicable, GenerationError) as exc:
            last = exc
            continue
        geom = from_shape(new_shape, name=params["family"], heal=False)
        ana = analyze(geom)
        results = run_rules(ana, profile=profile)
        res = next(r for r in results if r["rule_id"] == target)
        # Reject unintended topology damage (e.g. a fillet patch that only
        # becomes invalid once meshed): the label must describe the part.
        stray_topo = [r["rule_id"] for r in results
                      if r["status"] == "fail" and r["category"] == "topology" and r["rule_id"] != target]
        if stray_topo:
            last = GenerationError(f"{defect}: unintended topology failures {stray_topo}")
            continue
        # a design-rule defect must be clearly beyond its limit, so the label
        # does not hinge on measurement noise (all DFM limits are minimums)
        if (res["status"] == "fail" and res["category"] == "manufacturability"
                and not res["findings"][0]["measured"] <= (1 - DEFECT_MARGIN) * float(res["threshold"])):
            last = GenerationError(f"{defect}: {res['findings'][0]['measured']:.3f} is within "
                                   f"{DEFECT_MARGIN:.0%} of the limit {res['threshold']}")
            continue
        if res["status"] == "fail":
            info["faces"] = sorted({f for fd in res["findings"] for f in fd["faces"]})
            info["measured"] = res["findings"][0]["measured"]
            return new_params, new_shape, geom, ana, results, info
        last = GenerationError(f"{defect}: rule {target} did not fire")
    raise GenerationError(f"could not inject {defect}: {last}")

