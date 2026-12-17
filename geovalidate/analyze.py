"""Module 2: Geometry analysis.

Measures everything the rule engine and the feature extractor need:
global properties, per-face properties (type, area, draft, wall thickness,
radius/concavity of analytic surfaces), face adjacency with convexity,
B-Rep edge lengths, holes and mesh-level topology.

Wall thickness is measured by ray casting: from points sampled on every face
a ray is shot inward along the reversed normal and the distance to the
opposite surface is the local wall thickness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from .ingest import Geometry

DEFAULT_PULL = (0.0, 0.0, 1.0)

# Thickness sampling settings
THICKNESS_SAMPLES = 3000
MIN_SAMPLES_PER_FACE = 12
MIN_HIT_COSINE = 0.5  # reject grazing hits (> 60 degrees off the surface normal)
THICKNESS_PERCENTILE = 10

SHARP_EDGE_DEG = 25.0  # dihedral bend above which a face boundary is a sharp edge (B-Rep)
# For bare meshes a small fillet tessellated into two or three facets shows
# 30-45 degree creases, indistinguishable from real edges, so only bends above
# this are treated as sharp.
SHARP_EDGE_DEG_MESH = 60.0
# Mesh inputs: concave creases are measured up to this radius (mm).  The
# estimate from facets is approximate (it reads up to ~20 % low on doubly
# curved blends), so a crease is only reported when its radius is below the
# limit by more than MESH_RADIUS_TOLERANCE (relative).
MESH_CREASE_MAX_RADIUS = 2.0
MESH_RADIUS_TOLERANCE = 0.15
# Mesh normals are estimates; ignore the lowest 2 % of a face's area when
# taking its draft (B-Rep input uses exact normals and the true minimum).
# Draft on curved mesh regions that could not be fitted with a cylinder/cone
# is estimated (area-weighted median of the facet drafts); its uncertainty is
# subtracted from the limit before such a face is reported.
MESH_DRAFT_UNCERTAINTY = 0.3


@dataclass
class FaceInfo:
    index: int
    type: str
    area: float
    centroid: list
    normal: list
    draft_deg: float
    draft_uncertainty: float = 0.0  # > 0 only for estimated (mesh, unfitted) drafts
    thickness: float = float("nan")  # robust (10th percentile) wall thickness
    thickness_min: float = float("nan")
    n_thickness: int = 0
    radius: float = float("nan")
    concave: bool | None = None
    full_revolution: bool = False
    is_hole: bool = False


@dataclass
class Hole:
    faces: list
    diameter: float
    depth: float
    center: list
    axis: list
    edge_distance: float  # hole centre to nearest non-hole boundary
    edge_ratio: float  # edge_distance / diameter
    depth_ratio: float  # depth / diameter


@dataclass
class Analysis:
    geometry: Geometry
    pull_direction: tuple
    global_props: dict
    faces: list
    face_pairs: list
    edges: list
    holes: list
    topology: dict
    tri_draft_deg: np.ndarray
    thickness_samples: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)  # mesh regions fitted as cylinders/cones
    # mesh only: concave creases with an estimated radius below
    # MESH_CREASE_MAX_RADIUS, as {"faces", "radius", "midpoint"}
    creases: list = field(default_factory=list)

    @property
    def mesh(self) -> trimesh.Trimesh:
        return self.geometry.mesh

    @property
    def tri_face(self) -> np.ndarray:
        return self.geometry.tri_face


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def draft_angles(normals: np.ndarray, pull) -> np.ndarray:
    """Draft angle (degrees) of surfaces with the given unit normals.

    0 deg means the surface is parallel to the pull direction (no draft),
    90 deg means it is perpendicular to it.  The sign is ignored, so this is
    a two-sided (parting plane) check.
    """
    d = _unit(np.asarray(pull, dtype=float))
    return np.degrees(np.arcsin(np.clip(np.abs(normals @ d), 0.0, 1.0)))


def face_draft(mesh, tri_face, n_faces, pull, corner_normals=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-triangle and per-face draft from exact normals (B-Rep).

    A triangle's draft is the minimum over its three corner normals (or its
    flat normal without corner normals); a face's draft is the minimum over
    its triangles.
    """
    if corner_normals is not None and len(corner_normals) == len(mesh.faces):
        tri_draft = draft_angles(corner_normals.reshape(-1, 3), pull).reshape(-1, 3).min(axis=1)
    else:
        tri_draft = draft_angles(mesh.face_normals, pull)
    valid = mesh.area_faces > 1e-10
    per_face = np.full(n_faces, 90.0)
    np.minimum.at(per_face, tri_face[valid], tri_draft[valid])
    return tri_draft, per_face


def _mesh_creases(mesh, tri_face, exclude: set, max_radius: float = MESH_CREASE_MAX_RADIUS) -> list:
    """Concave creases of a bare mesh with their radius of curvature.

    A fillet tessellated into facets turns gradually, so no single edge is
    sharp.  Adjacent coplanar triangles are first merged into facets (the
    flat strips a curved surface is tessellated into); the centroid of a
    strip lies mid-way across it, at R' = R cos(D / 2) from the axis of an
    arc of radius R (facets spanning D) with the facet normal pointing at the
    axis.  For two facets the osculating-circle relation

        R ~= chord^2 / (h_i + h_j),   h_i = (c_j - c_i) . n_i  (height above
                                      the other's tangent plane, both > 0)

    is then exact (R'), and it only measures the curvature along the chord,
    so saddle-shaped blends (concave one way, convex the other) are not
    mistaken for tight corners.  Pairs must turn by 40-135 deg, which keeps
    the slight kinks of badly shaped triangles out.  A flat wall's centroid
    lies beyond the tangent point, which only over-estimates R (errs towards
    passing).
    Returns one entry per pair of face regions (smallest radius first).
    """
    from scipy.spatial import cKDTree
    from trimesh.graph import connected_components

    nt = len(mesh.faces)
    if nt < 2 or not len(mesh.face_adjacency):
        return []
    coplanar = mesh.face_adjacency[mesh.face_adjacency_angles < np.radians(1.0)]
    comps = connected_components(coplanar, nodes=np.arange(nt), min_len=1)
    facet = np.empty(nt, dtype=np.int64)
    for k, comp in enumerate(comps):
        facet[comp] = k
    nf = len(comps)
    area = mesh.area_faces
    fa = np.bincount(facet, weights=area, minlength=nf)
    ok = fa > 1e-12
    c = np.zeros((nf, 3))
    nrm = np.zeros((nf, 3))
    np.add.at(c, facet, mesh.triangles_center * area[:, None])
    np.add.at(nrm, facet, mesh.face_normals * area[:, None])
    c[ok] /= fa[ok, None]
    nrm = _unit(nrm)
    # region of each facet (largest share of its area)
    region = np.zeros(nf, dtype=np.int64)
    best = np.zeros(nf)
    for r_ in np.unique(tri_face):
        w = np.bincount(facet[tri_face == r_], weights=area[tri_face == r_], minlength=nf)
        better = w > best
        region[better] = r_
        best[better] = w[better]
    if exclude:
        ok &= ~np.isin(region, list(exclude))
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return []
    rho = 2 * max_radius * np.sin(np.radians(135 / 2))
    pairs = cKDTree(c[idx]).query_pairs(rho, output_type="ndarray")
    if not len(pairs):
        return []
    i, j = idx[pairs[:, 0]], idx[pairs[:, 1]]
    theta = np.arccos(np.clip(np.einsum("ij,ij->i", nrm[i], nrm[j]), -1, 1))
    d = c[j] - c[i]
    chord = np.linalg.norm(d, axis=1)
    hi = np.einsum("ij,ij->i", d, nrm[i])
    hj = np.einsum("ij,ij->i", -d, nrm[j])
    concave = (hi > 0.05 * chord) & (hj > 0.05 * chord)
    sel = concave & (theta >= np.radians(40)) & (theta <= np.radians(135))
    if not sel.any():
        return []
    i, j = i[sel], j[sel]
    radius = chord[sel] ** 2 / (hi[sel] + hj[sel])
    keep = radius < max_radius
    out: dict[tuple, dict] = {}
    for ia, jb, r_ in zip(i[keep], j[keep], radius[keep]):
        key = (int(min(region[ia], region[jb])), int(max(region[ia], region[jb])))
        if key not in out or r_ < out[key]["radius"]:
            out[key] = {"faces": sorted(set(key)), "radius": float(r_),
                        "midpoint": ((c[ia] + c[jb]) / 2).tolist()}
    return sorted(out.values(), key=lambda e: e["radius"])


def _face_tris(tri_face: np.ndarray, n_faces: int) -> list:
    order = np.argsort(tri_face, kind="stable")
    tf = tri_face[order]
    starts = np.searchsorted(tf, np.arange(n_faces))
    ends = np.searchsorted(tf, np.arange(n_faces), side="right")
    return [order[a:b] for a, b in zip(starts, ends)]


def face_drafts(geom, face_types: list, fits: dict, pull):
    """Per-triangle draft, per-face draft and per-face draft uncertainty.

    * B-Rep: exact surface normals, minimum over the face.
    * Mesh, planar region: exact (flat) normal.
    * Mesh, region fitted as a cylinder/cone: normals of the fitted surface at
      the vertices, minimum over the face.
    * Mesh, other curved region: area-weighted median of the facet drafts,
      with ``MESH_DRAFT_UNCERTAINTY`` (single badly shaped facets are common
      in tessellations and must not fail a well-drafted face).
    """
    mesh, tri_face, n_faces = geom.mesh, geom.tri_face, geom.n_faces
    if geom.source == "brep":
        tri, per = face_draft(mesh, tri_face, n_faces, pull, geom.corner_normals)
        return tri, per, np.zeros(n_faces)
    flat = draft_angles(mesh.face_normals, pull)
    tri = flat.copy()
    per = np.full(n_faces, 90.0)
    unc = np.zeros(n_faces)
    areas = mesh.area_faces
    for i, tris in enumerate(_face_tris(tri_face, n_faces)):
        tris = tris[areas[tris] > 1e-10]
        if not len(tris):
            continue
        ftype = face_types[i] if i < len(face_types) else "curved"
        if ftype == "plane":
            # a planar region has one normal: use the area-weighted mean,
            # which is robust to single badly shaped triangles
            nm = _unit((mesh.face_normals[tris] * areas[tris, None]).sum(axis=0))
            tri[tris] = flat[tris]
            per[i] = float(draft_angles(nm[None, :], pull)[0])
        elif i in fits:
            fp = fits[i]
            axis = _unit(fp["axis"])
            corners = mesh.vertices[mesh.faces[tris]].reshape(-1, 3)
            rel = corners - fp["origin"]
            radial = _unit(rel - np.outer(rel @ axis, axis))
            normals = _unit(radial - fp.get("k", 0.0) * axis)
            d = draft_angles(normals, pull).reshape(-1, 3).min(axis=1)
            tri[tris] = d
            per[i] = float(d.min())
        else:
            order = np.argsort(flat[tris])
            cw = np.cumsum(areas[tris][order])
            per[i] = float(flat[tris][order][np.searchsorted(cw, 0.5 * cw[-1])])
            unc[i] = MESH_DRAFT_UNCERTAINTY
    return tri, per, unc


def cast_rays(mesh, origins, directions):
    """First hit of each ray. Returns (distance, triangle) arrays, nan/-1 if no hit."""
    n = len(origins)
    dist = np.full(n, np.nan)
    tri = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return dist, tri
    idx_tri, idx_ray, locs = mesh.ray.intersects_id(
        ray_origins=origins, ray_directions=directions, multiple_hits=False, return_locations=True
    )
    if len(idx_ray):
        d = np.linalg.norm(locs - origins[idx_ray], axis=1)
        # keep nearest per ray (multiple_hits=False should already do this)
        order = np.argsort(-d)
        dist[idx_ray[order]] = d[order]
        tri[idx_ray[order]] = idx_tri[order]
    return dist, tri


# ---------------------------------------------------------------------------
# B-Rep specific
# ---------------------------------------------------------------------------

_TYPE_NAMES = {
    "PLANE": "plane",
    "CYLINDER": "cylinder",
    "CONE": "cone",
    "SPHERE": "sphere",
    "TORUS": "torus",
    "BSPLINE": "bspline",
    "BEZIER": "bspline",
    "REVOLUTION": "revolution",
    "EXTRUSION": "extrusion",
    "OFFSET": "offset",
}


def _surface_info(face):
    """Return (type, params) for a cadquery Face; params hold axis data."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import (
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )

    try:
        gtype = _TYPE_NAMES.get(face.geomType(), "other")
    except Exception:
        gtype = "other"
    params = {}
    try:
        ad = BRepAdaptor_Surface(face.wrapped)
        st = ad.GetType()
        if st == GeomAbs_Cylinder:
            c = ad.Cylinder()
            ax = c.Axis()
            params = {"origin": _pnt(ax.Location()), "axis": _dir(ax.Direction()), "radius": c.Radius()}
        elif st == GeomAbs_Cone:
            c = ad.Cone()
            ax = c.Axis()
            params = {"origin": _pnt(ax.Location()), "axis": _dir(ax.Direction())}
        elif st == GeomAbs_Torus:
            t = ad.Torus()
            ax = t.Axis()
            params = {
                "origin": _pnt(ax.Location()),
                "axis": _dir(ax.Direction()),
                "major": t.MajorRadius(),
                "minor": t.MinorRadius(),
            }
        elif st == GeomAbs_Sphere:
            s = ad.Sphere()
            params = {"origin": _pnt(s.Location()), "radius": s.Radius()}
    except Exception:
        params = {}
    return gtype, params


ANALYTIC_TYPES = ("plane", "cylinder", "cone", "sphere", "torus")
CANONICAL_TOL = 1e-3  # mm; free-form faces this close to a plane / cylinder / cone / sphere are treated as one


def _recognize_canonical(face):
    """Plane / cylinder / cone / sphere hidden in a B-spline or swept face.

    STEP files often store analytic surfaces as B-splines or surfaces of
    revolution; recognising them keeps hole detection and fillet radii
    working.  Returns (type, params) or (None, {}).
    """
    from OCP.gp import gp_Cone, gp_Cylinder, gp_Pln, gp_Sphere
    from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition

    try:
        rec = ShapeAnalysis_CanonicalRecognition(face.wrapped)
        pln = gp_Pln()
        if rec.IsPlane(CANONICAL_TOL, pln):
            return "plane", {}
        cyl = gp_Cylinder()
        if rec.IsCylinder(CANONICAL_TOL, cyl):
            ax = cyl.Axis()
            return "cylinder", {"origin": _pnt(ax.Location()), "axis": _dir(ax.Direction()), "radius": cyl.Radius()}
        cone = gp_Cone()
        if rec.IsCone(CANONICAL_TOL, cone):
            ax = cone.Axis()
            return "cone", {"origin": _pnt(ax.Location()), "axis": _dir(ax.Direction())}
        sph = gp_Sphere()
        if rec.IsSphere(CANONICAL_TOL, sph):
            return "sphere", {"origin": _pnt(sph.Location()), "radius": sph.Radius()}
    except Exception:
        pass
    return None, {}


def _curvature_radius(face, n: int = 9):
    """Smallest concave and convex radii of curvature of a B-Rep face.

    Samples the exact surface (``BRepLProp_SLProps``) on an n x n grid of the
    face's parameter range, keeping points inside the trimmed face.  Concave
    means the surface bends towards the outward normal (an internal fillet).
    Returns (min_concave_radius, min_convex_radius); inf when there is none.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepTools import BRepTools
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED

    f = face.wrapped
    try:
        umin, umax, vmin, vmax = BRepTools.UVBounds_s(f)
        surf = BRepAdaptor_Surface(f)
        props = BRepLProp_SLProps(surf, 2, 1e-7)
        cls = BRepTopAdaptor_FClass2d(f, 1e-7)
    except Exception:
        return float("inf"), float("inf")
    flip = f.Orientation() == TopAbs_REVERSED
    concave, convex = float("inf"), float("inf")
    eps = 1e-3
    for u in np.linspace(umin, umax, n):
        for v in np.linspace(vmin, vmax, n):
            # nudge off the boundary, where curvature can be undefined
            uu = umin + (u - umin) * (1 - 2 * eps) + (umax - umin) * eps
            vv = vmin + (v - vmin) * (1 - 2 * eps) + (vmax - vmin) * eps
            try:
                if cls.Perform(gp_Pnt2d(uu, vv)) not in (TopAbs_IN, TopAbs_ON):
                    continue
                props.SetParameters(uu, vv)
                if not props.IsCurvatureDefined():
                    continue
                k = (props.MaxCurvature(), props.MinCurvature())
            except Exception:
                continue
            for ki in k:
                # OCCT: positive curvature = surface bends towards its normal;
                # the face's outward normal is the surface normal, reversed
                # for reversed faces.
                kk = -ki if flip else ki
                if abs(kk) < 1e-9:
                    continue
                r = 1.0 / abs(kk)
                if kk > 0:
                    concave = min(concave, r)
                else:
                    convex = min(convex, r)
    return concave, convex


def _pnt(p):
    return np.array([p.X(), p.Y(), p.Z()])


def _dir(d):
    return np.array([d.X(), d.Y(), d.Z()])


def _brep_edges(geom: Geometry, face_index_of):
    """List B-Rep edges with length and adjacent face indices."""
    import cadquery as cq
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(geom.shape.wrapped, TopAbs_EDGE, TopAbs_FACE, emap)
    edges = []
    for i in range(1, emap.Extent() + 1):
        e = TopoDS.Edge_s(emap.FindKey(i))
        if BRep_Tool.Degenerated_s(e):
            continue
        try:
            length = float(cq.Edge(e).Length())
        except Exception:
            continue
        fids = sorted({face_index_of(f) for f in emap.FindFromIndex(i)} - {-1})
        edges.append({"index": len(edges), "length": length, "faces": fids})
    return edges


def _count_subshapes(occ_shape, kind) -> int:
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(occ_shape, kind, m)
    return m.Extent()


# ---------------------------------------------------------------------------
# analysis steps
# ---------------------------------------------------------------------------

def _mesh_topology(mesh: trimesh.Trimesh, tri_face: np.ndarray) -> dict:
    edges_sorted = mesh.edges_sorted
    edges_face = mesh.edges_face
    uniq, inverse, counts = np.unique(edges_sorted, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    per_edge_count = counts[inverse]
    boundary_tris = np.unique(edges_face[per_edge_count == 1])
    nonmanifold_tris = np.unique(edges_face[per_edge_count > 2])
    n_boundary = int((counts == 1).sum())
    n_nonmanifold = int((counts > 2).sum())

    # winding: a directed edge appearing twice means two neighbours disagree
    f = mesh.faces
    directed = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    dir_tri = np.tile(np.arange(len(f)), 3)
    _, dinv, dcounts = np.unique(directed, axis=0, return_inverse=True, return_counts=True)
    dinv = dinv.reshape(-1)
    bad = dcounts[dinv] > 1
    # exclude non-manifold edges, which are reported separately
    und_sorted = np.sort(directed, axis=1)
    _, uinv, ucounts = np.unique(und_sorted, axis=0, return_inverse=True, return_counts=True)
    uinv = uinv.reshape(-1)
    bad &= ucounts[uinv] == 2
    inconsistent_tris = np.unique(dir_tri[bad])
    winding_ok = len(inconsistent_tris) == 0

    watertight = n_boundary == 0 and n_nonmanifold == 0
    signed_volume = float(mesh.volume) if watertight else float("nan")

    return {
        "watertight": bool(watertight),
        "boundary_edges": n_boundary,
        "boundary_faces": sorted({int(x) for x in tri_face[boundary_tris]}),
        "nonmanifold_edges": n_nonmanifold,
        "nonmanifold_faces": sorted({int(x) for x in tri_face[nonmanifold_tris]}),
        "winding_consistent": bool(winding_ok),
        "inconsistent_faces": sorted({int(x) for x in tri_face[inconsistent_tris]}),
        "signed_volume": signed_volume,
        "inverted": bool(watertight and signed_volume < 0),
        "bodies": int(mesh.body_count),
    }


def _face_pairs(mesh: trimesh.Trimesh, tri_face: np.ndarray, sharp_deg: float = SHARP_EDGE_DEG) -> list:
    adj = mesh.face_adjacency
    if len(adj) == 0:
        return []
    fa = tri_face[adj[:, 0]]
    fb = tri_face[adj[:, 1]]
    cross = fa != fb
    if not cross.any():
        return []
    angles = np.degrees(mesh.face_adjacency_angles[cross])
    convex = mesh.face_adjacency_convex[cross]
    edge_v = mesh.face_adjacency_edges[cross]
    lengths = np.linalg.norm(mesh.vertices[edge_v[:, 0]] - mesh.vertices[edge_v[:, 1]], axis=1)
    a = np.minimum(fa[cross], fb[cross])
    b = np.maximum(fa[cross], fb[cross])
    keys = a * (int(tri_face.max()) + 1) + b
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    splits = np.flatnonzero(np.diff(keys_s)) + 1
    pairs = []
    for grp in np.split(order, splits):
        w = lengths[grp]
        total = float(w.sum())
        ang = angles[grp]
        med = float(np.median(ang))
        conv_frac = float((convex[grp] * w).sum() / total) if total > 0 else 1.0
        concave = conv_frac < 0.5
        pairs.append({
            "a": int(a[grp[0]]),
            "b": int(b[grp[0]]),
            "length": total,
            "angle_deg": med,
            "max_angle_deg": float(ang.max()),
            "convex_frac": conv_frac,
            "concave": bool(concave),
            "sharp": bool(med > sharp_deg),
            "midpoint": mesh.vertices[edge_v[grp[len(grp) // 2]]].mean(axis=0).tolist(),
        })
    return pairs


def _axis_stats(points, normals, origin, axis):
    """Radial statistics of points around an axis."""
    axis = _unit(axis)
    rel = points - origin
    t = rel @ axis
    radial = rel - np.outer(t, axis)
    r = np.linalg.norm(radial, axis=1)
    return t, radial, r


def _angular_coverage_full(radial, axis, max_gap_deg=40.0) -> bool:
    axis = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(axis, ref))
    v = np.cross(axis, u)
    ang = np.sort(np.degrees(np.arctan2(radial @ v, radial @ u)))
    if len(ang) < 3:
        return False
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    return bool(gaps.max() < max_gap_deg)


def _fit_axis_surface(mesh, tris, corner_normals):
    """Fit a cylinder / cone to a mesh region; returns (type, params) or (None, {}).

    The axis is the direction the normals are most perpendicular to (smallest
    eigenvector of their covariance); the centre comes from a least-squares
    circle fit of the vertices projected along the axis.  Regions that are
    nearly flat, doubly curved or poorly fitted are rejected.
    """
    if len(tris) < 4:
        return None, {}
    w = mesh.area_faces[tris]
    if w.sum() <= 0:
        return None, {}
    n = _unit(corner_normals[tris].mean(axis=1)) if corner_normals is not None else mesh.face_normals[tris]
    # On a cylinder or cone n . axis is constant, so the axis is the direction
    # in which the normals do not vary: smallest eigenvector of their
    # (centred) covariance.  The arc must be wide enough to define it.
    mean_n = (n * w[:, None]).sum(axis=0) / w.sum()
    d = n - mean_n
    cov = (d * w[:, None]).T @ d / w.sum()
    evals, evecs = np.linalg.eigh(cov)
    if evals[1] < 5e-5 or evals[0] > 0.15 * evals[1]:
        return None, {}
    axis = _unit(evecs[:, 0])
    vidx = np.unique(mesh.faces[tris].reshape(-1))
    pts = mesh.vertices[vidx]
    if len(pts) < 5:
        return None, {}
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(axis, ref))
    v = np.cross(axis, u)
    x, y, t = pts @ u, pts @ v, pts @ axis
    # Algebraic fit that is exact for a cone r(t) = r0 + k t (and a cylinder):
    #   x^2 + y^2 = 2 cx x + 2 cy y + a + b t + c t^2
    t0 = t.mean()
    tt = t - t0
    cone = np.ptp(t) > 1e-6
    A = np.column_stack([x, y, np.ones_like(x)] + ([tt, tt * tt] if cone else []))
    try:
        sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    except np.linalg.LinAlgError:
        return None, {}
    cx, cy = sol[0] / 2, sol[1] / 2
    r = np.hypot(x - cx, y - cy)
    if not np.all(np.isfinite(r)) or r.mean() <= 0 or r.mean() > 1e4:
        return None, {}
    if cone:
        k, r0 = np.polyfit(tt, r, 1)
        resid = r - (k * tt + r0)
    else:
        k, resid = 0.0, r - r.mean()
    if np.std(resid) > 0.02 * r.mean() + 1e-3:
        return None, {}
    # the fitted surface's normals must agree with the mesh normals (rejects
    # e.g. a flat wall merged with its corner rounds)
    c = mesh.triangles_center[tris]
    rel = c - (cx * u + cy * v)
    radial = _unit(rel - np.outer(rel @ axis, axis))
    fn = _unit(radial - k * axis)
    dev = np.degrees(np.arccos(np.clip(np.abs(np.sum(fn * n, axis=1)), 0, 1)))
    order = np.argsort(dev)
    cw = np.cumsum(w[order]) / w.sum()
    if dev[order][np.searchsorted(cw, 0.5)] > 3.0 or dev[order][min(np.searchsorted(cw, 0.95), len(dev) - 1)] > 10.0:
        return None, {}
    # place the origin at the region's mid-height so that axis tilt errors
    # are not amplified when regions are compared for coaxiality
    origin = cx * u + cy * v + t0 * axis
    gtype = "cylinder" if abs(k) < np.tan(np.radians(0.5)) else "cone"
    return gtype, {"origin": origin, "axis": axis, "k": float(k)}


def _analytic_face_props(info: FaceInfo, gtype, params, mesh, tris):
    """Fill radius / concavity / revolution for analytic curved faces."""
    if not len(tris):
        return None
    verts_idx = np.unique(mesh.faces[tris].reshape(-1))
    pts = mesh.vertices[verts_idx]
    cents = mesh.triangles_center[tris]
    norms = mesh.face_normals[tris]
    if gtype in ("cylinder", "cone") and "axis" in params:
        origin, axis = params["origin"], _unit(params["axis"])
        t, radial, r = _axis_stats(pts, None, origin, axis)
        tc, radc, rc = _axis_stats(cents, None, origin, axis)
        ok = rc > 1e-9
        if not ok.any():
            return None
        concave = float(np.mean(np.sum(norms[ok] * (radc[ok] / rc[ok, None]), axis=1))) < 0
        # radius around mid-depth (relevant for drafted / conical holes)
        tmin, tmax = float(t.min()), float(t.max())
        mid = (tmin + tmax) / 2
        band = np.abs(t - mid) <= max((tmax - tmin) / 6, 1e-6)
        rmid = float(np.mean(r[band])) if band.any() else float(np.mean(r))
        info.radius = rmid
        info.concave = bool(concave)
        info.full_revolution = _angular_coverage_full(radial, axis)
        return {
            "origin": origin,
            "axis": axis,
            "tmin": tmin,
            "tmax": tmax,
            "radius": rmid,
            "radial": radial,
        }
    if gtype == "torus" and "axis" in params:
        origin, axis = params["origin"], _unit(params["axis"])
        tc, radc, rc = _axis_stats(cents, None, origin, axis)
        tube = origin + _unit(radc) * params["major"]  # nearest point on the tube centre circle
        to_pt = cents - tube
        info.radius = float(params["minor"])
        info.concave = bool(float(np.mean(np.sum(norms * _unit(to_pt), axis=1))) < 0)
        return None
    if gtype == "sphere" and "origin" in params:
        to_pt = _unit(cents - params["origin"])
        info.radius = float(params["radius"])
        info.concave = bool(float(np.mean(np.sum(norms * to_pt, axis=1))) < 0)
        return None
    return None


def _thickness(mesh, tri_face, n_faces, diag, rng):
    """Ray-cast wall thickness samples; returns per-face stats and samples."""
    areas = mesh.area_faces
    face_area = np.bincount(tri_face, weights=areas, minlength=n_faces)
    total = float(face_area.sum()) or 1.0
    per_face_n = np.maximum(MIN_SAMPLES_PER_FACE, np.round(THICKNESS_SAMPLES * face_area / total)).astype(int)
    per_face_n[face_area <= 0] = 0

    tri_order = np.argsort(tri_face, kind="stable")
    tf_sorted = tri_face[tri_order]
    starts = np.searchsorted(tf_sorted, np.arange(n_faces))
    ends = np.searchsorted(tf_sorted, np.arange(n_faces), side="right")

    chosen = []
    for f in range(n_faces):
        k = per_face_n[f]
        if k == 0:
            continue
        tris = tri_order[starts[f]:ends[f]]
        w = areas[tris]
        if w.sum() <= 0:
            continue
        chosen.append(rng.choice(tris, size=k, p=w / w.sum()))
    if not chosen:
        empty = np.array([])
        return np.full(n_faces, np.nan), np.full(n_faces, np.nan), np.zeros(n_faces, int), {
            "points": empty.reshape(0, 3), "values": empty, "faces": empty.astype(int), "n_cast": 0}
    tris = np.concatenate(chosen)
    r1 = np.sqrt(rng.random(len(tris)))
    r2 = rng.random(len(tris))
    tv = mesh.triangles[tris]
    pts = (1 - r1)[:, None] * tv[:, 0] + (r1 * (1 - r2))[:, None] * tv[:, 1] + (r1 * r2)[:, None] * tv[:, 2]
    normals = mesh.face_normals[tris]
    eps = max(1e-3, 1e-5 * diag)
    origins = pts - normals * eps
    dirs = -normals
    dist, hit_tri = cast_rays(mesh, origins, dirs)
    valid = np.isfinite(dist) & (hit_tri >= 0) & (dist > 1e-3)
    cosines = np.zeros(len(tris))
    if valid.any():
        cosines[valid] = np.sum(dirs[valid] * mesh.face_normals[hit_tri[valid]], axis=1)
    valid &= cosines >= MIN_HIT_COSINE
    values = np.where(valid, dist + eps, np.nan)
    src_face = tri_face[tris]

    thick = np.full(n_faces, np.nan)
    thick_min = np.full(n_faces, np.nan)
    n_ok = np.zeros(n_faces, dtype=int)
    for f in np.unique(src_face):
        vals = values[(src_face == f) & valid]
        n_ok[f] = len(vals)
        if len(vals) == 0:
            continue
        thick_min[f] = float(vals.min())
        thick[f] = float(np.percentile(vals, THICKNESS_PERCENTILE)) if len(vals) >= 5 else float(vals.min())
    samples = {"points": pts[valid], "values": values[valid], "faces": src_face[valid], "n_cast": int(len(tris))}
    return thick, thick_min, n_ok, samples


def _holes(mesh, tri_face, faces: list, axis_data: dict, diag: float, loose: bool = False) -> list:
    """Group concave full-revolution cylinders/cones into holes; measure them.

    ``loose`` widens the coaxial tolerances for fitted (mesh) surfaces.
    """
    ang_tol = 1 - np.cos(np.radians(3.0)) if loose else 1e-4
    line_tol = 0.08 if loose else 1e-3
    cand = [f for f in faces if f.type in ("cylinder", "cone") and f.concave and f.index in axis_data]
    groups: list[list[int]] = []
    for f in cand:
        ad = axis_data[f.index]
        placed = False
        for g in groups:
            g0 = axis_data[g[0]]
            if abs(abs(float(np.dot(ad["axis"], g0["axis"]))) - 1) > ang_tol:
                continue
            # distance between axis lines
            w = ad["origin"] - g0["origin"]
            dline = np.linalg.norm(w - np.dot(w, g0["axis"]) * g0["axis"])
            if dline > line_tol * max(1.0, g0["radius"]):
                continue
            if abs(ad["radius"] - g0["radius"]) > 0.25 * g0["radius"]:
                continue
            # must overlap / touch along the axis (same bore)
            t0 = (ad["origin"] - g0["origin"]) @ g0["axis"]
            sgn = 1.0 if np.dot(ad["axis"], g0["axis"]) > 0 else -1.0
            lo = t0 + sgn * ad["tmin"]
            hi = t0 + sgn * ad["tmax"]
            lo, hi = min(lo, hi), max(lo, hi)
            if hi < g0["tmin"] - 1e-3 * diag or lo > g0["tmax"] + 1e-3 * diag:
                continue
            g.append(f.index)
            placed = True
            break
        if not placed:
            groups.append([f.index])

    def group_geo(g):
        g0 = axis_data[g[0]]
        axis = g0["axis"]
        ts = []
        for i in g:
            ad = axis_data[i]
            t0 = (ad["origin"] - g0["origin"]) @ axis
            sgn = 1.0 if np.dot(ad["axis"], axis) > 0 else -1.0
            ts += [t0 + sgn * ad["tmin"], t0 + sgn * ad["tmax"]]
        tmin, tmax = min(ts), max(ts)
        radius = float(np.average([faces[i].radius for i in g], weights=[max(faces[i].area, 1e-9) for i in g]))
        # taper: radius as a linear function of the axial position
        pts = np.vstack([mesh.vertices[np.unique(mesh.faces[tri_face == i].reshape(-1))] for i in g])
        tp_, _, rp_ = _axis_stats(pts, None, g0["origin"], axis)
        tc = (tmin + tmax) / 2
        k = float(np.polyfit(tp_ - tc, rp_, 1)[0]) if np.ptp(tp_) > 1e-6 else 0.0
        return {"axis": axis, "origin": g0["origin"], "tmin": tmin, "tmax": tmax, "radius": radius,
                "tc": tc, "k": k}

    def on_surface(points, hg):
        t, radial, r = _axis_stats(points, None, hg["origin"], hg["axis"])
        tol = 0.15 * hg["radius"] + 0.05
        r_exp = hg["radius"] + hg["k"] * (t - hg["tc"])
        return (np.abs(r - r_exp) <= tol) & (t >= hg["tmin"] - tol) & (t <= hg["tmax"] + tol), radial

    ggeo = [group_geo(g) for g in groups]
    extra_radial: list[list] = [[] for _ in groups]
    if loose and groups:
        # Mesh walls are split into several regions and the narrow ones are
        # too small to fit on their own: absorb curved regions lying on a
        # group's surface before judging whether the group goes all round.
        grouped = {i for g in groups for i in g}
        tri_order = np.argsort(tri_face, kind="stable")
        tf_sorted = tri_face[tri_order]
        for f in faces:
            if f.index in grouped:
                continue
            lo, hi = np.searchsorted(tf_sorted, [f.index, f.index + 1])
            tris = tri_order[lo:hi]
            if not len(tris):
                continue
            verts = mesh.vertices[np.unique(mesh.faces[tris].reshape(-1))]
            for k, hg in enumerate(ggeo):
                # a single facet column of a wall is planar: accept planar
                # regions only when parallel to the axis (not hole bottoms)
                if f.type == "plane" and abs(float(np.dot(f.normal, hg["axis"]))) > 0.5:
                    continue
                ok, radial = on_surface(verts, hg)
                if ok.all():
                    groups[k].append(f.index)
                    extra_radial[k].append(radial)
                    grouped.add(f.index)
                    break

    max_gap = 75.0 if loose else 40.0
    accepted, geo = [], []
    for k, g in enumerate(groups):
        fitted = [i for i in g if i in axis_data]
        radial = np.vstack([axis_data[i]["radial"] for i in fitted] + extra_radial[k])
        if not (all(faces[i].full_revolution for i in g) or _angular_coverage_full(radial, ggeo[k]["axis"], max_gap)):
            continue
        accepted.append(g)
        geo.append(ggeo[k])

    if loose and accepted:
        # a wall strip whose own fit came out slightly off forms a group of
        # its own; give its faces to the hole whose surface they lie on
        taken = {i for g in accepted for i in g}
        for g in groups:
            if g in accepted:
                continue
            for fi in g:
                if fi in taken:
                    continue
                verts = mesh.vertices[np.unique(mesh.faces[tri_face == fi].reshape(-1))]
                for k, hg in enumerate(geo):
                    if on_surface(verts, hg)[0].all():
                        accepted[k].append(fi)
                        taken.add(fi)
                        break

    def on_hole_wall(points, skip=-1):
        """True for points lying on the wall of any detected hole (except ``skip``)."""
        pts = np.atleast_2d(points)
        out = np.zeros(len(pts), dtype=bool)
        for k, hg in enumerate(geo):
            if k != skip:
                out |= on_surface(pts, hg)[0]
        return out

    hole_face_set = {i for g in accepted for i in g}

    holes = []
    for k, g in enumerate(accepted):
        hg = geo[k]
        axis, radius = hg["axis"], hg["radius"]
        depth = float(hg["tmax"] - hg["tmin"])
        diameter = 2 * radius
        center = hg["origin"] + axis * (hg["tmin"] + hg["tmax"]) / 2

        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = _unit(np.cross(axis, ref))
        v = np.cross(axis, u)
        angs = np.radians(np.arange(0, 360, 10))
        dirs = np.cos(angs)[:, None] * u + np.sin(angs)[:, None] * v
        eps = max(0.02, 0.02 * radius) + (0.03 * radius if loose else 0.0)
        origins = center + dirs * (radius + eps)
        dist, hit = cast_rays(mesh, origins, dirs)
        hit_pts = origins + dirs * np.nan_to_num(dist)[:, None]
        other_wall = on_hole_wall(hit_pts, skip=k)
        best = np.nan
        for j, (d, h) in enumerate(zip(dist, hit)):
            if not np.isfinite(d) or h < 0:
                continue
            if int(tri_face[h]) in hole_face_set or other_wall[j]:
                continue  # spacing to another hole is not an edge distance
            e = radius + eps + d
            best = e if not np.isfinite(best) else min(best, e)
        for i in g:
            faces[i].is_hole = True
        holes.append(Hole(
            faces=sorted(int(i) for i in g),
            diameter=diameter,
            depth=depth,
            center=center.tolist(),
            axis=axis.tolist(),
            edge_distance=float(best),
            edge_ratio=float(best / diameter) if np.isfinite(best) and diameter > 0 else float("nan"),
            depth_ratio=float(depth / diameter) if diameter > 0 else float("nan"),
        ))
    return holes


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def analyze(geom: Geometry, pull_direction=DEFAULT_PULL, seed: int = 0) -> Analysis:
    """Measure a loaded geometry."""
    mesh = geom.mesh
    tri_face = geom.tri_face
    n_faces = geom.n_faces
    rng = np.random.default_rng(seed)

    bmin, bmax = mesh.bounds
    dims = bmax - bmin
    diag = float(np.linalg.norm(dims)) or 1.0
    topo = _mesh_topology(mesh, tri_face)

    tri_area = mesh.area_faces
    face_area = np.bincount(tri_face, weights=tri_area, minlength=n_faces)
    weighted_c = np.zeros((n_faces, 3))
    weighted_n = np.zeros((n_faces, 3))
    np.add.at(weighted_c, tri_face, mesh.triangles_center * tri_area[:, None])
    np.add.at(weighted_n, tri_face, mesh.face_normals * tri_area[:, None])
    safe_area = np.where(face_area > 0, face_area, 1.0)
    centroids = weighted_c / safe_area[:, None]
    mean_normals = _unit(weighted_n)

    thick, thick_min, n_thick, samples = _thickness(mesh, tri_face, n_faces, diag, rng)

    # face types
    tri_order = np.argsort(tri_face, kind="stable")
    tf_sorted = tri_face[tri_order]
    starts = np.searchsorted(tf_sorted, np.arange(n_faces))
    ends = np.searchsorted(tf_sorted, np.arange(n_faces), side="right")

    faces: list[FaceInfo] = []
    axis_data: dict[int, dict] = {}
    fits: dict[int, dict] = {}
    for i in range(n_faces):
        tris = tri_order[starts[i]:ends[i]]
        curv = None
        if geom.source == "brep" and i < len(geom.faces):
            gtype, params = _surface_info(geom.faces[i])
            if gtype not in ANALYTIC_TYPES:
                rtype, rparams = _recognize_canonical(geom.faces[i])
                if rtype is not None:
                    gtype, params = rtype, rparams
                else:
                    curv = _curvature_radius(geom.faces[i])
        else:
            params = {}
            if len(tris):
                dev = np.degrees(np.arccos(np.clip(mesh.face_normals[tris] @ mean_normals[i], -1, 1)))
                gtype = "plane" if dev.max() < 1.0 else "curved"
            else:
                gtype = "plane"
            if gtype == "curved":
                fit_type, fit_params = _fit_axis_surface(mesh, tris, geom.corner_normals)
                if fit_type is not None:
                    gtype, params = fit_type, fit_params
                    fits[i] = fit_params
        info = FaceInfo(
            index=i,
            type=gtype,
            area=float(face_area[i]),
            centroid=centroids[i].tolist(),
            normal=mean_normals[i].tolist(),
            draft_deg=90.0,
            thickness=float(thick[i]),
            thickness_min=float(thick_min[i]),
            n_thickness=int(n_thick[i]),
        )
        ad = _analytic_face_props(info, gtype, params, mesh, tris)
        if curv is not None:
            # free-form face: radius from the exact surface curvature
            concave_r, convex_r = curv
            if np.isfinite(concave_r):
                info.concave, info.radius = True, float(concave_r)
            elif np.isfinite(convex_r):
                info.concave, info.radius = False, float(convex_r)
        if ad is not None:
            axis_data[i] = ad
        faces.append(info)

    tri_draft, per_face_draft, draft_unc = face_drafts(geom, [f.type for f in faces], fits, pull_direction)
    for f in faces:
        f.draft_deg = float(per_face_draft[f.index])
        f.draft_uncertainty = float(draft_unc[f.index])

    holes = _holes(mesh, tri_face, faces, axis_data, diag, loose=geom.source != "brep")
    pairs = _face_pairs(mesh, tri_face, SHARP_EDGE_DEG if geom.source == "brep" else SHARP_EDGE_DEG_MESH)
    creases = []
    if geom.source != "brep":
        creases = _mesh_creases(mesh, tri_face, {f.index for f in faces if f.is_hole})

    if geom.source == "brep":
        from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
        from OCP.TopTools import TopTools_IndexedMapOfShape

        fmap = TopTools_IndexedMapOfShape()
        for f in geom.faces:
            fmap.Add(f.wrapped)

        def face_index_of(f):
            return fmap.FindIndex(f) - 1

        edges = _brep_edges(geom, face_index_of)
        occ = geom.shape.wrapped
        n_shells = _count_subshapes(occ, TopAbs_SHELL)
        n_solids = _count_subshapes(occ, TopAbs_SOLID)
        n_vertices = _count_subshapes(occ, TopAbs_VERTEX)
        n_edges = len(edges)
    else:
        edges = []
        n_shells = topo["bodies"]
        n_solids = topo["bodies"] if topo["watertight"] else 0
        n_vertices = len(mesh.vertices)
        n_edges = len(pairs)

    volume = abs(float(mesh.volume))
    area = float(tri_area.sum())
    com = mesh.center_mass.tolist() if topo["watertight"] else mesh.triangles_center.mean(axis=0).tolist()
    global_props = {
        "volume_mm3": volume,
        "area_mm2": area,
        "bbox_min": bmin.tolist(),
        "bbox_max": bmax.tolist(),
        "bbox_dims": dims.tolist(),
        "diagonal_mm": diag,
        "center_of_mass": com,
        "faces": n_faces,
        "edges": n_edges,
        "vertices": n_vertices,
        "shells": n_shells,
        "solids": n_solids,
        "triangles": int(len(mesh.faces)),
    }
    return Analysis(
        geometry=geom,
        pull_direction=tuple(float(x) for x in pull_direction),
        global_props=global_props,
        faces=faces,
        face_pairs=pairs,
        edges=edges,
        holes=holes,
        topology=topo,
        tri_draft_deg=tri_draft,
        thickness_samples=samples,
        fits=fits,
        creases=creases,
    )
