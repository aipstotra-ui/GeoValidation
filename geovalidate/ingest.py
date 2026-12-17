"""Module 1: Ingestion & healing.

Loads STEP / IGES (B-Rep) and STL / OBJ (mesh) files into a common
:class:`Geometry` object.  Every geometry carries a triangle mesh whose
triangles are tagged with the index of the face they belong to, so the rest
of the pipeline can work the same way for both kinds of input.

Healing is deliberately light: it never hides a defect the rules are meant to
report (open shells are not filled, flipped faces are not re-oriented).  What
it does change is written to ``healing_log`` and reported as Info findings.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

BREP_EXTENSIONS = {".step", ".stp", ".iges", ".igs"}
MESH_EXTENSIONS = {".stl", ".obj"}
SUPPORTED_EXTENSIONS = BREP_EXTENSIONS | MESH_EXTENSIONS


@dataclass
class Geometry:
    """A loaded part, ready for analysis."""

    name: str
    source: str  # "brep" or "mesh"
    mesh: trimesh.Trimesh  # merged triangle mesh (vertices shared between faces)
    tri_face: np.ndarray  # face index for every triangle of ``mesh``
    n_faces: int
    shape: object | None = None  # cadquery.Shape for B-Rep input
    faces: list = field(default_factory=list)  # cadquery.Face per face index (B-Rep only)
    corner_normals: np.ndarray | None = None  # (n_triangles, 3, 3) exact surface normals at triangle corners
    healing_log: list = field(default_factory=list)
    file_sha256: str | None = None


class IngestError(RuntimeError):
    """Raised when a file cannot be read as geometry."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_close_vertices(vertices: np.ndarray, faces: np.ndarray, tol: float):
    """Merge vertices closer than ``tol``; drop triangles that collapse.

    Returns (new_vertices, new_faces, kept_triangle_mask, n_merged).
    """
    n = len(vertices)
    if n == 0:
        return vertices, faces, np.ones(len(faces), bool), 0
    tree = cKDTree(vertices)
    pairs = tree.query_pairs(tol, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
    else:
        labels = np.arange(n)
    uniq, first = np.unique(labels, return_index=True)
    remap = np.searchsorted(uniq, labels).astype(np.int64)
    new_vertices = vertices[first]
    new_faces = remap[faces]
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    return new_vertices, new_faces[keep], keep, n - len(new_vertices)


def tessellation_tolerance(diag: float) -> tuple[float, float]:
    """Linear and angular deflection used for B-Rep tessellation."""
    lin = float(np.clip(diag * 0.0015, 0.01, 0.25))
    return lin, 0.3


# ---------------------------------------------------------------------------
# B-Rep
# ---------------------------------------------------------------------------

def _brep_free_edge_count(occ_shape) -> int:
    """Number of edges used by exactly one face (open boundary)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(occ_shape, TopAbs_EDGE, TopAbs_FACE, emap)
    free = 0
    for i in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge_s(emap.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        faces = []
        for f in emap.FindFromIndex(i):
            if not any(f.IsSame(g) for g in faces):
                faces.append(f)
        if len(faces) == 1:
            # a seam edge appears twice on the same (closed) face: not free
            if BRep_Tool.IsClosed_s(edge, TopoDS.Face_s(faces[0])):
                continue
            free += 1
    return free


def _read_brep_file(path: str):
    ext = os.path.splitext(path)[1].lower()
    from OCP.IFSelect import IFSelect_RetDone

    if ext in (".step", ".stp"):
        from OCP.STEPControl import STEPControl_Reader

        reader = STEPControl_Reader()
    else:
        from OCP.IGESControl import IGESControl_Reader

        reader = IGESControl_Reader()
    status = reader.ReadFile(path)
    if status != IFSelect_RetDone:
        raise IngestError(f"Could not read {os.path.basename(path)} (reader status {status}).")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise IngestError(f"{os.path.basename(path)} contains no geometry.")
    return shape


def heal_brep(occ_shape, log: list):
    """Light B-Rep healing: fix invalid topology, sew small gaps."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape

    shape = occ_shape
    try:
        valid = BRepCheck_Analyzer(shape).IsValid()
    except Exception:  # pragma: no cover - analyzer failure is itself a defect
        valid = False
    if not valid:
        try:
            fixer = ShapeFix_Shape(shape)
            fixer.Perform()
            fixed = fixer.Shape()
            if BRepCheck_Analyzer(fixed).IsValid():
                shape = fixed
                log.append({"action": "shape_fix", "detail": "Repaired invalid B-Rep topology (ShapeFix)."})
            else:
                log.append({"action": "shape_fix_failed", "detail": "B-Rep is invalid and could not be fully repaired."})
        except Exception:
            log.append({"action": "shape_fix_failed", "detail": "B-Rep is invalid and could not be repaired."})

    free_before = _brep_free_edge_count(shape)
    if free_before > 0:
        try:
            sewing = BRepBuilderAPI_Sewing(1e-3)
            sewing.Add(shape)
            sewing.Perform()
            sewn = sewing.SewedShape()
            free_after = _brep_free_edge_count(sewn)
            if free_after < free_before:
                shape = sewn
                log.append({
                    "action": "sewing",
                    "detail": f"Sewed small gaps: open edges reduced from {free_before} to {free_after}.",
                })
        except Exception:
            pass
    return shape


def tessellate_brep(cq_shape):
    """Tessellate a B-Rep; returns (mesh, tri_face, faces, corner_normals).

    ``corner_normals`` are evaluated on the exact B-Rep surface at the
    triangle corners (oriented outward), which is far more accurate than the
    normals of the flat triangles for drafts on curved faces.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    faces = cq_shape.Faces()
    bb = cq_shape.BoundingBox()
    diag = float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2)) or 1.0
    lin, ang = tessellation_tolerance(diag)
    BRepMesh_IncrementalMesh(cq_shape.wrapped, lin, False, ang, True)

    verts, tris, tri_face, cnormals = [], [], [], []
    offset = 0
    for idx, face in enumerate(faces):
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if poly is None:
            continue
        trsf = loc.Transformation()
        nn = poly.NbNodes()
        v = np.empty((nn, 3))
        for i in range(nn):
            p = poly.Node(i + 1).Transformed(trsf)
            v[i] = (p.X(), p.Y(), p.Z())
        nt = poly.NbTriangles()
        t = np.empty((nt, 3), dtype=np.int64)
        for i in range(nt):
            a, b, c = poly.Triangle(i + 1).Get()
            t[i] = (a - 1, b - 1, c - 1)
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        # triangle normals (fallback) and exact surface normals per node
        tri_n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        ln = np.linalg.norm(tri_n, axis=1, keepdims=True)
        tri_n = tri_n / np.where(ln > 0, ln, 1.0)
        node_n = np.full((nn, 3), np.nan)
        if poly.HasUVNodes():
            gprop = BRepGProp_Face(face.wrapped)
            pnt, vec = gp_Pnt(), gp_Vec()
            for i in range(nn):
                uv = poly.UVNode(i + 1)
                try:
                    gprop.Normal(uv.X(), uv.Y(), pnt, vec)
                    mag = vec.Magnitude()
                    if mag > 1e-12:
                        node_n[i] = (vec.X() / mag, vec.Y() / mag, vec.Z() / mag)
                except Exception:
                    pass
        corner = node_n[t]  # (nt, 3, 3)
        bad = ~np.isfinite(corner).all(axis=2)
        # guard against orientation mismatches: corner normals must agree with the triangle
        agree = np.einsum("tij,tj->ti", np.nan_to_num(corner), tri_n) > 0
        bad |= ~agree
        corner[bad] = np.repeat(tri_n[:, None, :], 3, axis=1)[bad]
        verts.append(v)
        tris.append(t + offset)
        tri_face.append(np.full(nt, idx, dtype=np.int64))
        cnormals.append(corner)
        offset += nn
    if not tris:
        raise IngestError("Tessellation produced no triangles.")
    v = np.vstack(verts)
    t = np.vstack(tris)
    tf = np.concatenate(tri_face)
    cn = np.vstack(cnormals)
    v, t, keep, _ = _merge_close_vertices(v, t, tol=max(1e-6 * diag, 1e-7))
    tf = tf[keep]
    cn = cn[keep]
    mesh = trimesh.Trimesh(vertices=v, faces=t, process=False)
    return mesh, tf, faces, cn


def from_shape(cq_shape, name: str = "part", heal: bool = True, file_hash: str | None = None) -> Geometry:
    """Build a :class:`Geometry` from an in-memory CadQuery shape."""
    import cadquery as cq

    log: list = []
    occ = cq_shape.wrapped if hasattr(cq_shape, "wrapped") else cq_shape
    if heal:
        occ = heal_brep(occ, log)
    shape = cq.Shape.cast(occ)
    if not shape.Faces():
        raise IngestError("The file contains no surfaces (faces).")
    mesh, tri_face, faces, corner_normals = tessellate_brep(shape)
    return Geometry(
        name=name,
        source="brep",
        mesh=mesh,
        tri_face=tri_face,
        n_faces=len(faces),
        shape=shape,
        faces=faces,
        corner_normals=corner_normals,
        healing_log=log,
        file_sha256=file_hash,
    )


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------

def segment_mesh_faces(mesh: trimesh.Trimesh, step_deg: float = 15.0, region_deg: float = 50.0) -> np.ndarray:
    """Group mesh triangles into face-like regions by region growing.

    Neighbouring triangles join a region when they bend by less than
    ``step_deg`` and stay within ``region_deg`` of the region's seed normal.
    """
    n = len(mesh.faces)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    normals = mesh.face_normals
    adj = mesh.face_adjacency
    angles = np.degrees(mesh.face_adjacency_angles)
    ok = angles < step_deg
    neighbours = [[] for _ in range(n)]
    for (a, b), good in zip(adj, ok):
        if good:
            neighbours[a].append(b)
            neighbours[b].append(a)
    cos_region = np.cos(np.radians(region_deg))
    order = np.argsort(-mesh.area_faces)  # seed from big triangles first
    current = 0
    for seed in order:
        if labels[seed] >= 0:
            continue
        seed_n = normals[seed]
        labels[seed] = current
        stack = [seed]
        while stack:
            tri = stack.pop()
            for nb in neighbours[tri]:
                if labels[nb] < 0 and float(np.dot(normals[nb], seed_n)) >= cos_region:
                    labels[nb] = current
                    stack.append(nb)
        current += 1
    return labels


def smooth_corner_normals(mesh: trimesh.Trimesh, labels: np.ndarray) -> np.ndarray:
    """Estimate surface normals at triangle corners for a bare mesh.

    Each corner gets the area-weighted average normal of the triangles that
    share its vertex *within the same face region*, so curved surfaces get
    smooth normals while sharp edges between regions stay sharp.  Flat
    triangle normals on a coarsely tessellated cone can be off by a degree or
    more, which matters for draft checks.
    """
    f = mesh.faces
    n = len(f)
    if n == 0:
        return np.zeros((0, 3, 3))
    weighted = mesh.face_normals * mesh.area_faces[:, None]
    corners = f.reshape(-1)
    corner_lab = np.repeat(labels, 3)
    key = corners.astype(np.int64) * (int(labels.max()) + 1) + corner_lab
    uniq, inv = np.unique(key, return_inverse=True)
    acc = np.zeros((len(uniq), 3))
    np.add.at(acc, inv, np.repeat(weighted, 3, axis=0))
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = acc / np.where(ln > 0, ln, 1.0)
    out = acc[inv].reshape(n, 3, 3)
    # fall back to the flat normal where averaging failed
    bad = np.linalg.norm(out, axis=2) < 0.5
    flat = np.repeat(mesh.face_normals[:, None, :], 3, axis=1)
    out[bad] = flat[bad]
    return out


def from_mesh(mesh: trimesh.Trimesh, name: str = "part", file_hash: str | None = None) -> Geometry:
    log: list = []
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        raise IngestError("The mesh contains no triangles.")
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) or 1.0
    v, f, keep, _ = _merge_close_vertices(v, f, tol=max(1e-6 * diag, 1e-7))
    n_degenerate = int((~keep).sum())
    # duplicate triangles (same three vertices)
    key = np.sort(f, axis=1)
    _, uniq_idx = np.unique(key, axis=0, return_index=True)
    n_dup = len(f) - len(uniq_idx)
    if n_dup:
        f = f[np.sort(uniq_idx)]
    if n_degenerate:
        log.append({"action": "remove_degenerate", "detail": f"Removed {n_degenerate} degenerate (zero-area) triangles."})
    if n_dup:
        log.append({"action": "remove_duplicate", "detail": f"Removed {n_dup} duplicate triangles."})
    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    # zero-area triangles that survived merging
    area = m.area_faces
    tiny = area <= 1e-12
    if tiny.any():
        m = trimesh.Trimesh(vertices=v, faces=f[~tiny], process=False)
        log.append({"action": "remove_degenerate", "detail": f"Removed {int(tiny.sum())} zero-area triangles."})
    labels = segment_mesh_faces(m)
    return Geometry(
        name=name,
        source="mesh",
        mesh=m,
        tri_face=labels,
        n_faces=int(labels.max() + 1),
        corner_normals=smooth_corner_normals(m, labels),
        healing_log=log,
        file_sha256=file_hash,
    )


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def load_file(path: str, name: str | None = None) -> Geometry:
    """Load a CAD or mesh file into a :class:`Geometry`."""
    if not os.path.isfile(path):
        raise IngestError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    name = name or os.path.basename(path)
    digest = file_sha256(path)
    if ext in BREP_EXTENSIONS:
        import cadquery as cq

        occ = _read_brep_file(path)
        geom = from_shape(cq.Shape.cast(occ), name=name, heal=True, file_hash=digest)
        return geom
    if ext in MESH_EXTENSIONS:
        try:
            loaded = trimesh.load(path, force="mesh", process=False)
        except Exception as exc:  # pragma: no cover - depends on file
            raise IngestError(f"Could not read mesh {name}: {exc}") from exc
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise IngestError(f"{name} contains no triangles.")
        return from_mesh(loaded, name=name, file_hash=digest)
    raise IngestError(
        f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def export_step(cq_shape, path: str) -> None:
    """Write a CadQuery shape (solid or open shell) to STEP."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    occ = cq_shape.wrapped if hasattr(cq_shape, "wrapped") else cq_shape
    writer.Transfer(occ, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise IngestError(f"Failed to write STEP file {path}")
