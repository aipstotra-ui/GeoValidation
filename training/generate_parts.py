"""Module 8: Synthetic part generator.

Builds plausible mechanical parts in code with randomised parameters:

* ``plate``     - drafted plate with drafted holes, optional filleted pockets
* ``l_bracket`` - two drafted plates joined at 90 deg with an inner fillet and base holes
* ``box``       - drafted, shelled housing open at the bottom, with optional bosses and ribs

Every part is described by a plain ``params`` dict so the defect injector can
regenerate it with one property changed.  All parts are designed to be valid
for the default (injection molding) profile: walls >= 1.8 mm, draft >= 1.5 deg
everywhere (pull direction +Z), filleted internal corners and holes at least
2.2 diameters from any edge.  :func:`generate_good_part` additionally checks
the result with the rule engine and retries if anything fails.
"""

from __future__ import annotations

import math

import numpy as np

FAMILIES = ["plate", "l_bracket", "box"]

MIN_GOOD_WALL = 1.8
EDGE_RATIO_GOOD = 2.25  # hole centre to edge, in diameters (rule: >= 2.0)


class GenerationError(RuntimeError):
    """Parameters could not be turned into valid geometry."""


def _tan(deg: float) -> float:
    return math.tan(math.radians(deg))


def _r(rng, lo, hi):
    return float(rng.uniform(lo, hi))


# ---------------------------------------------------------------------------
# geometry helpers (CadQuery)
# ---------------------------------------------------------------------------

def _cq():
    import cadquery as cq

    return cq


def _rounded_prism(cx, cy, z0, a, b, height, corner_r, taper_deg, downward=False):
    """Rounded-rectangle prism extruded up (or down) with a taper.

    Positive taper shrinks the profile along the extrusion direction.
    """
    cq = _cq()
    normal = (0, 0, -1) if downward else (0, 0, 1)
    plane = cq.Plane(origin=(cx, cy, z0), xDir=(1, 0, 0), normal=normal)
    wp = cq.Workplane(plane)
    if corner_r > 1e-6:
        sk = wp.sketch().rect(a, b).vertices().fillet(corner_r).finalize()
    else:
        sk = wp.rect(a, b)
    if abs(taper_deg) > 1e-9:
        return sk.extrude(height, taper=taper_deg)
    return sk.extrude(height)


def _stadium_prism(cx, cy, z0, length, width, height, along_x, taper_deg, downward=True):
    cq = _cq()
    normal = (0, 0, -1) if downward else (0, 0, 1)
    plane = cq.Plane(origin=(cx, cy, z0), xDir=(1, 0, 0) if along_x else (0, 1, 0), normal=normal)
    wp = cq.Workplane(plane).slot2D(length, width)
    if abs(taper_deg) > 1e-9:
        return wp.extrude(height, taper=taper_deg)
    return wp.extrude(height)


def _frustum(cx, cy, z0, height, r0, r1, downward=False):
    """Cone frustum (or cylinder) from z0 with radius r0 at z0 and r1 at the far end."""
    cq = _cq()
    direction = cq.Vector(0, 0, -1) if downward else cq.Vector(0, 0, 1)
    if abs(r0 - r1) < 1e-7:
        return cq.Solid.makeCylinder(r0, height, cq.Vector(cx, cy, z0), direction)
    return cq.Solid.makeCone(r0, r1, height, cq.Vector(cx, cy, z0), direction)


def _hole_tool(x, y, z_bottom, z_top, d_mid, draft_deg, extend=1.0):
    """Drafted hole tool between two heights; diameter ``d_mid`` at mid-height.

    The hole widens towards +Z (draft for a core pulled upward).
    """
    zm = (z_bottom + z_top) / 2
    za, zb = z_bottom - extend, z_top + extend
    r_mid = d_mid / 2
    t = _tan(draft_deg)
    r0 = r_mid + (za - zm) * t
    r1 = r_mid + (zb - zm) * t
    if r0 <= 0.05:
        raise GenerationError("hole too small for its draft")
    return _frustum(x, y, za, zb - za, r0, r1)


def _select_edges(solid, pred):
    return [e for e in solid.Edges() if pred(e)]


def _single_solid(wp_or_shape):
    cq = _cq()
    shape = wp_or_shape.val() if isinstance(wp_or_shape, cq.Workplane) else wp_or_shape
    solids = shape.Solids() if hasattr(shape, "Solids") else []
    if len(solids) != 1:
        raise GenerationError(f"expected one solid, got {len(solids)}")
    s = solids[0]
    if not s.isValid():
        raise GenerationError("invalid solid")
    return s


def _clean(shape):
    try:
        return shape.clean()
    except Exception:
        return shape


# ---------------------------------------------------------------------------
# Plate
# ---------------------------------------------------------------------------

def _place_holes_rect(rng, n, x0, x1, y0, y1, d_range, keepouts, edge_ratio, extra_margin,
                      existing=(), edge_sides=(True, True, True, True), clearance=1.0, extra_ok=None):
    """Rejection-sample hole centres inside [x0,x1]x[y0,y1].

    The rectangle is the part outline at the hole's mid-depth.  Sides flagged
    in ``edge_sides`` (x0, x1, y0, y1) are real part edges and get the
    edge-distance margin; the others only need ``clearance``.
    """
    holes = list(existing)
    placed = []
    for _ in range(n):
        d_hi = min(d_range[1], (x1 - x0) / (2 * edge_ratio + 0.6), (y1 - y0) / (2 * edge_ratio + 0.6))
        if d_hi < d_range[0]:
            break
        for _attempt in range(80):
            d = _r(rng, d_range[0], d_hi)
            m_edge = edge_ratio * d + extra_margin
            m_free = d / 2 + clearance
            mx0 = m_edge if edge_sides[0] else m_free
            mx1 = m_edge if edge_sides[1] else m_free
            my0 = m_edge if edge_sides[2] else m_free
            my1 = m_edge if edge_sides[3] else m_free
            if x1 - x0 <= mx0 + mx1 or y1 - y0 <= my0 + my1:
                continue
            x = _r(rng, x0 + mx0, x1 - mx1)
            y = _r(rng, y0 + my0, y1 - my1)
            if extra_ok is not None and not extra_ok(x, y, d):
                continue
            ok = True
            for (hx, hy, hd) in holes + placed:
                if math.hypot(x - hx, y - hy) < (d + hd) / 2 + max(4.0, 0.9 * max(d, hd)):
                    ok = False
                    break
            if ok:
                for (kx0, ky0, kx1, ky1) in keepouts:
                    dx = max(kx0 - x, 0, x - kx1)
                    dy = max(ky0 - y, 0, y - ky1)
                    if math.hypot(dx, dy) < m_edge:
                        ok = False
                        break
            if ok:
                placed.append((x, y, d))
                break
    return placed


def sample_plate(rng) -> dict:
    L = _r(rng, 20, 200)
    W = _r(rng, 20, 150)
    t = _r(rng, 2.0, 15.0)
    draft = _r(rng, 1.5, 4.0)
    tp = _tan(draft)
    edge_fillet = _r(rng, 0.5, min(1.5, t / 3)) if rng.random() < 0.5 and t >= 2.5 else 0.0
    # the corner radius shrinks by t*tan(draft) towards the top; keep it above the edge fillet
    rc_lo = t * tp + max(1.0, edge_fillet + 0.5)
    corner_r = _r(rng, rc_lo, max(rc_lo + 0.5, min(10.0 + t * tp, min(L, W) / 4)))
    # outline at mid-depth (sides lean inward going up)
    hx, hy = L / 2 - (t / 2) * tp, W / 2 - (t / 2) * tp

    p = {
        "family": "plate",
        "length": L, "width": W, "thickness": t,
        "draft_walls": draft, "draft_holes": draft, "draft_features": draft,
        "corner_r": corner_r, "edge_fillet": edge_fillet,
        "pockets": [], "holes": [],
    }
    if t >= 4.0:
        for _ in range(int(rng.integers(0, 4))):
            add_plate_pocket(rng, p)
    keepouts = [pk["rect"] for pk in p["pockets"]]
    holes = _place_holes_rect(rng, int(rng.integers(0, 9)), -hx, hx, -hy, hy, (3.0, 12.0), keepouts,
                              EDGE_RATIO_GOOD, 0.3)
    p["holes"] = [{"x": x, "y": y, "d": d} for (x, y, d) in holes]
    return p


def add_plate_pocket(rng, p: dict, floor: float | None = None, attempts: int = 40):
    """Try to add a filleted, drafted pocket to plate params; returns it or None.

    ``floor`` forces the remaining floor thickness (used by the thin-wall injector).
    """
    L, W, t = p["length"], p["width"], p["thickness"]
    tp = _tan(p["draft_features"])
    tpw = _tan(p["draft_walls"])
    for _attempt in range(attempts):
        if floor is None:
            if t < 3.0:
                return None
            depth = _r(rng, 1.0, t - 2.0)
        else:
            depth = t - floor
        if depth < 1.0:
            return None
        pa = _r(rng, 6, max(6.5, L * 0.5))
        pb = _r(rng, 6, max(6.5, W * 0.5))
        top_grow = depth * tp
        margin = 3.0 + top_grow + t * tpw
        if pa + 2 * margin > L or pb + 2 * margin > W:
            continue
        cx = _r(rng, -L / 2 + margin + pa / 2, L / 2 - margin - pa / 2)
        cy = _r(rng, -W / 2 + margin + pb / 2, W / 2 - margin - pb / 2)
        rect = (cx - pa / 2 - top_grow, cy - pb / 2 - top_grow, cx + pa / 2 + top_grow, cy + pb / 2 + top_grow)
        if any(
            not (rect[2] + 4 < q[0] or q[2] + 4 < rect[0] or rect[3] + 4 < q[1] or q[3] + 4 < rect[1])
            for q in (pk["rect"] for pk in p["pockets"])
        ):
            continue
        clash = False
        for h in p.get("holes", []):
            dx = max(rect[0] - h["x"], 0, h["x"] - rect[2])
            dy = max(rect[1] - h["y"], 0, h["y"] - rect[3])
            if math.hypot(dx, dy) < EDGE_RATIO_GOOD * h["d"] + 0.3:
                clash = True
                break
        if clash:
            continue
        rc = _r(rng, 1.2, max(1.3, min(6.0, pa / 2 - 0.5, pb / 2 - 0.5)))
        rf = _r(rng, 0.6, max(0.65, min(2.0, 0.8 * rc, depth - 0.3)))
        if rf >= depth - 0.2:
            continue
        pocket = {"cx": cx, "cy": cy, "a": pa, "b": pb, "depth": depth,
                  "corner_r": rc, "floor_r": rf, "rect": rect}
        p["pockets"].append(pocket)
        return pocket
    return None


def build_plate(p: dict):
    t = p["thickness"]
    body = _rounded_prism(0, 0, 0, p["length"], p["width"], t, p["corner_r"], p["draft_walls"])
    if p.get("edge_fillet", 0) > 0:
        body = body.faces(">Z").edges().fillet(p["edge_fillet"])
    solid = _single_solid(body)
    for pk in p["pockets"]:
        depth = pk["depth"]
        tool = _rounded_prism(pk["cx"], pk["cy"], t - depth, pk["a"], pk["b"], depth + 1.0,
                              pk["corner_r"], -p["draft_features"])
        if pk.get("floor_r", 0) > 0:
            tool = tool.faces("<Z").edges().fillet(pk["floor_r"])
        solid = solid.cut(tool.val())
    for h in p["holes"]:
        solid = solid.cut(_hole_tool(h["x"], h["y"], 0.0, t, h["d"], p["draft_holes"]))
    return _single_solid(_clean(solid))


# ---------------------------------------------------------------------------
# L-bracket
# ---------------------------------------------------------------------------

def sample_l_bracket(rng) -> dict:
    for _ in range(100):
        Lb = _r(rng, 30, 120)
        W = _r(rng, 20, 100)
        tb = _r(rng, 2.0, 10.0)
        H = _r(rng, 20, 80)
        ta = _r(rng, 2.0, 10.0)
        draft = _r(rng, 1.5, 2.5)
        tp = _tan(draft)
        ta0 = ta + 2 * H * tp  # arm thickness at z = 0
        x_in = ta0 - tb * tp  # arm inner face at the base top
        fillet = _r(rng, 0.8, min(5.0, 0.8 * tb, 0.8 * ta, 0.5 * H))
        # free base region for holes (outline at the base mid-depth)
        x0 = x_in + fillet + 1.0
        x1 = Lb - (tb / 2) * tp
        hy = W / 2 - (tb / 2) * tp
        n_holes = int(rng.integers(2, 7))
        # The arm side of the free region is not an edge (the material continues
        # into the arm), so it only needs clearance; the real edge on that side is
        # the bracket's back face at x = 0.
        back = (tb / 2) * tp

        def far_from_back(x, y, d, back=back):
            return x - back >= EDGE_RATIO_GOOD * d + 0.3

        holes = _place_holes_rect(rng, n_holes, x0, x1, -hy, hy, (3.0, 10.0), [], EDGE_RATIO_GOOD, 0.3,
                                  edge_sides=(False, True, True, True), clearance=1.0, extra_ok=far_from_back)
        if len(holes) >= 2:
            return {
                "family": "l_bracket",
                "base_length": Lb, "width": W, "base_thickness": tb,
                "arm_height": H, "arm_thickness": ta,
                "draft_walls": draft, "draft_holes": draft, "draft_features": draft,
                "inner_fillet": fillet,
                "holes": [{"x": x, "y": y, "d": d} for (x, y, d) in holes],
            }
    raise GenerationError("could not place bracket holes")


def build_l_bracket(p: dict):
    Lb, W, tb, H, ta = p["base_length"], p["width"], p["base_thickness"], p["arm_height"], p["arm_thickness"]
    dw = p["draft_walls"]
    tp = _tan(dw)
    ta0 = ta + 2 * H * tp
    base = _rounded_prism(Lb / 2, 0, 0, Lb, W, tb, 0.0, dw)
    arm = _rounded_prism(ta0 / 2, 0, 0, ta0, W, H, 0.0, dw)
    solid = _single_solid(_clean(base.union(arm, clean=True).val()))
    x_in = ta0 - tb * tp
    if p.get("inner_fillet", 0) > 0:
        def is_inner(e):
            bb = e.BoundingBox()
            return (abs(bb.zmin - tb) < 1e-4 and abs(bb.zmax - tb) < 1e-4
                    and abs(bb.xmin - x_in) < 1e-3 and abs(bb.xmax - x_in) < 1e-3 and bb.ylen > 0.5 * W)

        edges = _select_edges(solid, is_inner)
        if len(edges) != 1:
            raise GenerationError(f"inner edge selection found {len(edges)} edges")
        solid = solid.fillet(p["inner_fillet"], edges)
    for h in p["holes"]:
        solid = solid.cut(_hole_tool(h["x"], h["y"], 0.0, tb, h["d"], p["draft_holes"]))
    return _single_solid(_clean(solid))


# ---------------------------------------------------------------------------
# Box / housing
# ---------------------------------------------------------------------------

def _box_ceiling_region(p):
    """Flat inner ceiling region (x0, y0, x1, y1) and its height."""
    L, Wd, H, w = p["length"], p["width"], p["height"], p["wall"]
    tp = _tan(p["draft_walls"])
    zc = H - w
    # inner wall position at the ceiling height (offset of the drafted outer wall)
    half_x = L / 2 - H * tp - w / math.cos(math.radians(p["draft_walls"])) + w * tp
    half_y = Wd / 2 - H * tp - w / math.cos(math.radians(p["draft_walls"])) + w * tp
    inset = max(p["top_r"] - w, 0.0) + 2.0
    return (-half_x + inset, -half_y + inset, half_x - inset, half_y - inset), zc


def sample_box(rng) -> dict:
    for _ in range(100):
        L = _r(rng, 40, 150)
        Wd = _r(rng, 30, 120)
        H = _r(rng, 15, 60)
        w = _r(rng, MIN_GOOD_WALL, 5.0)
        draft = _r(rng, 1.5, 3.5)
        tp = _tan(draft)
        tr_hi = min(H / 3, w + 4)
        if tr_hi < w + 1.0:
            continue
        top_r = _r(rng, w + 1.0, tr_hi)
        # the vertical corner radius shrinks by H*tan(draft) towards the top
        vr_lo = top_r + 0.5 + H * tp
        vr_hi = min(vr_lo + 4.0, min(L, Wd) / 3)
        if vr_hi < vr_lo:
            continue
        vr = _r(rng, vr_lo, vr_hi)
        p = {
            "family": "box", "length": L, "width": Wd, "height": H, "wall": w,
            "draft_walls": draft, "draft_holes": draft, "draft_features": draft,
            "vertical_r": vr, "top_r": top_r, "bosses": [], "ribs": [],
        }
        (x0, y0, x1, y1), zc = _box_ceiling_region(p)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        for _b in range(int(rng.integers(0, 5))):
            add_box_boss(rng, p)
        for _r_ in range(int(rng.integers(0, 5))):
            add_box_rib(rng, p)
        return p
    raise GenerationError("could not sample box")


def _box_feature_rects(p: dict) -> list:
    """Keep-out rectangles of the bosses and ribs already in box params."""
    tp = _tan(p["draft_features"])
    rects = []
    for b in p["bosses"]:
        m = b["r_end"] + b["height"] * tp + b.get("base_fillet", 0) + 2.0
        rects.append((b["x"] - m, b["y"] - m, b["x"] + m, b["y"] + m))
    for rb in p["ribs"]:
        t_base = rb["t_end"] + 2 * rb["height"] * tp
        half_len = (rb["length"] + t_base - rb["t_end"]) / 2
        hx_, hy_ = (half_len, t_base / 2) if rb["along_x"] else (t_base / 2, half_len)
        f = rb.get("base_fillet", 0) + 2.0
        rects.append((rb["x"] - hx_ - f, rb["y"] - hy_ - f, rb["x"] + hx_ + f, rb["y"] + hy_ + f))
    return rects


def _overlaps(rect, rects) -> bool:
    return any(not (rect[2] < q[0] or q[2] < rect[0] or rect[3] < q[1] or q[3] < rect[1]) for q in rects)


def add_box_boss(rng, p: dict, attempts: int = 30):
    """Try to add a drafted, filleted boss with a blind hole; returns it or None."""
    (x0, y0, x1, y1), zc = _box_ceiling_region(p)
    tp = _tan(p["draft_features"])
    max_h = min(25.0, zc - 3.0)
    if max_h < 5:
        return None
    rects = _box_feature_rects(p)
    for _a in range(attempts):
        hb = _r(rng, 5.0, max_h)
        d = _r(rng, 2.5, 4.0)
        r_end = _r(rng, EDGE_RATIO_GOOD * d + 0.3, EDGE_RATIO_GOOD * d + 2.5)
        r_top = r_end + hb * tp
        fr = _r(rng, 0.6, 1.5)
        m = r_top + fr + 2.0
        if x1 - x0 <= 2 * m or y1 - y0 <= 2 * m:
            continue
        cx, cy = _r(rng, x0 + m, x1 - m), _r(rng, y0 + m, y1 - m)
        if _overlaps((cx - m, cy - m, cx + m, cy + m), rects):
            continue
        boss = {"x": cx, "y": cy, "height": hb, "hole_d": d, "r_end": r_end,
                "hole_depth": 0.7 * hb, "base_fillet": fr}
        p["bosses"].append(boss)
        return boss
    return None


def add_box_rib(rng, p: dict, attempts: int = 30):
    """Try to add a free-standing drafted rib; returns it or None."""
    (x0, y0, x1, y1), zc = _box_ceiling_region(p)
    tp = _tan(p["draft_features"])
    max_rh = min(15.0, zc - 3.0)
    if max_rh < 3:
        return None
    rects = _box_feature_rects(p)
    for _a in range(attempts):
        hr = _r(rng, 3.0, max_rh)
        t_end = _r(rng, MIN_GOOD_WALL, 3.0)
        t_base = t_end + 2 * hr * tp
        length = _r(rng, max(10.0, t_base + 4), 40.0)
        along_x = bool(rng.random() < 0.5)
        fr = _r(rng, 0.6, 1.0)
        half_len = (length + t_base - t_end) / 2
        hx_, hy_ = (half_len, t_base / 2) if along_x else (t_base / 2, half_len)
        mx, my = hx_ + fr + 2.0, hy_ + fr + 2.0
        if x1 - x0 <= 2 * mx or y1 - y0 <= 2 * my:
            continue
        cx, cy = _r(rng, x0 + mx, x1 - mx), _r(rng, y0 + my, y1 - my)
        if _overlaps((cx - mx, cy - my, cx + mx, cy + my), rects):
            continue
        rib = {"x": cx, "y": cy, "length": length, "t_end": t_end, "height": hr,
               "along_x": along_x, "base_fillet": fr}
        p["ribs"].append(rib)
        return rib
    return None


def build_box(p: dict):
    L, Wd, H, w = p["length"], p["width"], p["height"], p["wall"]
    dw = p["draft_walls"]
    df = p["draft_features"]
    # Outer body minus a concentric inner body (open at the bottom).  The inner
    # body uses the same draft and radii reduced by the wall, so the wall is a
    # uniform ``w`` thick; this is more robust than an OCC shell/offset.
    tpw = _tan(dw)
    off = w / math.cos(math.radians(dw))
    outer = _rounded_prism(0, 0, 0, L, Wd, H, p["vertical_r"], dw)
    if p["top_r"] > 0:
        outer = outer.faces(">Z").edges().fillet(p["top_r"])
    vr_in = max(p["vertical_r"] - off, 0.0)
    inner = _rounded_prism(0, 0, -1.0, L - 2 * off + 2 * tpw, Wd - 2 * off + 2 * tpw, H - w + 1.0,
                           vr_in + tpw if vr_in > 0 else 0.0, dw)
    if p["top_r"] - w > 0:
        inner = inner.faces(">Z").edges().fillet(p["top_r"] - w)
    solid = _single_solid(_clean(outer.val().cut(inner.val())))
    zc = H - w
    tp = _tan(df)

    for b in p["bosses"]:
        hb = b["height"]
        r_top = b["r_end"] + hb * tp
        r_start = r_top + 0.5 * tp  # tool starts 0.5 mm inside the ceiling
        tool = _frustum(b["x"], b["y"], zc + 0.5, hb + 0.5, r_start, b["r_end"], downward=True)
        solid = _single_solid(_clean(solid.fuse(tool)))
        if b.get("base_fillet", 0) > 0:
            def at_boss_base(e, b=b, r_top=r_top):
                bb = e.BoundingBox()
                return (abs(bb.zmin - zc) < 1e-3 and abs(bb.zmax - zc) < 1e-3
                        and abs((bb.xmin + bb.xmax) / 2 - b["x"]) < 1e-2
                        and abs((bb.ymin + bb.ymax) / 2 - b["y"]) < 1e-2
                        and abs(bb.xlen / 2 - r_top) < 0.05)

            edges = _select_edges(solid, at_boss_base)
            if not edges:
                raise GenerationError("boss base edge not found")
            solid = solid.fillet(b["base_fillet"], edges)
        # blind hole from the boss end, narrowing upward (core pin pulled down);
        # the tool starts 1 mm below the boss so the cut is clean
        z_bot = zc - hb
        hd = b["hole_depth"]
        th = _tan(p["draft_holes"])
        r_bottom = b["hole_d"] / 2 + (hd / 2 + 1.0) * th
        r_hole_top = b["hole_d"] / 2 - (hd / 2) * th
        if r_hole_top <= 0.2:
            raise GenerationError("boss hole too small for its draft")
        tool = _frustum(b["x"], b["y"], z_bot - 1.0, hd + 1.0, r_bottom, r_hole_top)
        solid = _single_solid(_clean(solid.cut(tool)))

    for rb in p["ribs"]:
        t_base = rb["t_end"] + 2 * rb["height"] * tp
        t_start = t_base + 2 * 0.5 * tp
        tool = _stadium_prism(rb["x"], rb["y"], zc + 0.5, rb["length"] + (t_start - rb["t_end"]), t_start,
                              rb["height"] + 0.5, rb["along_x"], df)
        solid = _single_solid(_clean(solid.fuse(tool.val())))
        if rb.get("base_fillet", 0) > 0:
            hx_ = (rb["length"] + t_base) / 2 if rb["along_x"] else t_base / 2
            hy_ = t_base / 2 if rb["along_x"] else (rb["length"] + t_base) / 2

            def at_rib_base(e, rb=rb, hx_=hx_, hy_=hy_):
                bb = e.BoundingBox()
                return (abs(bb.zmin - zc) < 1e-3 and abs(bb.zmax - zc) < 1e-3
                        and bb.xmin >= rb["x"] - hx_ - 0.5 and bb.xmax <= rb["x"] + hx_ + 0.5
                        and bb.ymin >= rb["y"] - hy_ - 0.5 and bb.ymax <= rb["y"] + hy_ + 0.5)

            edges = _select_edges(solid, at_rib_base)
            if not edges:
                raise GenerationError("rib base edges not found")
            solid = solid.fillet(rb["base_fillet"], edges)
    return _single_solid(_clean(solid))


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

SAMPLERS = {"plate": sample_plate, "l_bracket": sample_l_bracket, "box": sample_box}
BUILDERS = {"plate": build_plate, "l_bracket": build_l_bracket, "box": build_box}


def sample_params(family: str, rng) -> dict:
    return SAMPLERS[family](rng)


def build(params: dict):
    """Build the CadQuery solid for a params dict. Raises GenerationError."""
    try:
        return BUILDERS[params["family"]](params)
    except GenerationError:
        raise
    except Exception as exc:  # OCC failures (fillet, shell, boolean)
        raise GenerationError(f"{type(exc).__name__}: {exc}") from exc


def generate_good_part(family: str, rng, verify: bool = True, max_tries: int = 25):
    """Sample, build and (optionally) verify a valid part.

    Returns (params, shape, geometry, analysis, rule_results).  When
    ``verify`` is False the last three are None.
    """
    from geovalidate.analyze import analyze
    from geovalidate.ingest import from_shape
    from geovalidate.rules import failed_rules, run_rules

    last_err = None
    for _ in range(max_tries):
        try:
            params = sample_params(family, rng)
            shape = build(params)
        except GenerationError as exc:
            last_err = exc
            continue
        if not verify:
            return params, shape, None, None, None
        geom = from_shape(shape, name=family, heal=False)
        ana = analyze(geom)
        results = run_rules(ana)
        bad = failed_rules(results)
        if not bad:
            return params, shape, geom, ana, results
        last_err = GenerationError(f"generated part failed rules {bad}")
    raise GenerationError(f"could not generate a valid {family}: {last_err}")
