"""3D viewer figures (Plotly) for the app and the HTML report.

Faces are coloured by the most severe open issue that touches them; heat-map
modes colour by wall thickness or draft angle instead.
"""

from __future__ import annotations

import numpy as np

SEVERITY_COLORS = {
    "Critical": "#d62728",  # red
    "Major": "#ff7f0e",  # orange
    "Minor": "#f2c80f",  # yellow
    "Info": "#1f77b4",  # blue
}
NO_ISSUE_COLOR = "#c8ccd2"  # gray
DIM_COLOR = "#e9ebee"
SEVERITY_RANK = {"Critical": 0, "Major": 1, "Minor": 2, "Info": 3}


def face_severity(n_faces: int, issues: list) -> list:
    """Most severe open issue severity per face (None if no issue)."""
    sev: list = [None] * n_faces
    for issue in issues:
        if issue.get("status") == "dismissed":
            continue
        for f in issue.get("faces") or []:
            if 0 <= f < n_faces:
                cur = sev[f]
                if cur is None or SEVERITY_RANK[issue["severity"]] < SEVERITY_RANK[cur]:
                    sev[f] = issue["severity"]
    return sev


def _feature_edges(analysis, sharp_only: bool = False):
    """Line segments along face boundaries (x, y, z lists with None breaks)."""
    mesh = analysis.mesh
    tf = analysis.tri_face
    adj = mesh.face_adjacency
    if len(adj) == 0:
        return [], [], []
    boundary = tf[adj[:, 0]] != tf[adj[:, 1]]
    if sharp_only:
        boundary &= np.degrees(mesh.face_adjacency_angles) > 25
    edges = mesh.face_adjacency_edges[boundary]
    # open boundary edges (open shells) too
    ec = mesh.edges_sorted
    uniq, counts = np.unique(ec, axis=0, return_counts=True)
    open_edges = uniq[counts == 1]
    if len(open_edges):
        edges = np.vstack([edges, open_edges]) if len(edges) else open_edges
    v = mesh.vertices
    xs, ys, zs = [], [], []
    for a, b in edges:
        xs += [v[a, 0], v[b, 0], None]
        ys += [v[a, 1], v[b, 1], None]
        zs += [v[a, 2], v[b, 2], None]
    return xs, ys, zs


def _limit_colorscale():
    """Red below the limit (first quarter), amber to the limit x2, green beyond."""
    return [[0.0, "#b42318"], [0.249, "#e5484d"], [0.25, "#f79009"], [0.5, "#fdd835"],
            [0.5001, "#a6d96a"], [1.0, "#1a7f37"]]


def make_figure(analysis, issues: list | None = None, mode: str = "severity",
                highlight_faces: list | None = None, height: int = 560, show_edges: bool = True,
                limits: dict | None = None):
    """Plotly figure of the part.

    mode: "severity" (default), "thickness" or "draft".
    highlight_faces: if given, those faces keep their colour and others are dimmed.
    limits: {"thickness": mm, "draft": deg} of the active profile; the
    thickness / draft colour scales run from 0 to 4x the limit, red below it.
    """
    import plotly.graph_objects as go

    limits = limits or {}
    issues = issues or []
    mesh = analysis.mesh
    tf = analysis.tri_face
    v = mesh.vertices
    f = mesh.faces
    n_faces = len(analysis.faces)
    sev = face_severity(n_faces, issues)
    hl = set(highlight_faces) if highlight_faces else None

    face_issues: dict[int, list] = {}
    for issue in issues:
        if issue.get("status") == "dismissed":
            continue
        for fi in issue.get("faces") or []:
            face_issues.setdefault(fi, []).append(f"{issue['issue_id']} {issue['title']} ({issue['severity']})")

    traces = []
    mesh_kw = dict(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], flatshading=True,
                   lighting=dict(ambient=0.55, diffuse=0.7, specular=0.15, roughness=0.6,
                                 facenormalsepsilon=0, vertexnormalsepsilon=0),
                   lightposition=dict(x=1000, y=1500, z=3000), hoverinfo="skip", name="part")
    if mode == "thickness":
        lim = float(limits.get("thickness") or 1.5)
        vals = np.array([fc.thickness for fc in analysis.faces], dtype=float)
        tri_vals = vals[tf]
        tri_vals = np.where(np.isfinite(tri_vals), tri_vals, 4 * lim)  # unmeasured: shown as thick
        traces.append(go.Mesh3d(intensity=np.clip(tri_vals, 0, 4 * lim), intensitymode="cell",
                                colorscale=_limit_colorscale(), cmin=0, cmax=4 * lim,
                                colorbar=dict(title=f"Wall mm<br>(limit {lim:g})"), **mesh_kw))
    elif mode == "draft":
        lim = float(limits.get("draft") or 1.0)
        tri_vals = np.clip(np.asarray(analysis.tri_draft_deg, dtype=float), 0, 4 * lim)
        traces.append(go.Mesh3d(intensity=tri_vals, intensitymode="cell", colorscale=_limit_colorscale(),
                                cmin=0, cmax=4 * lim, colorbar=dict(title=f"Draft °<br>(limit {lim:g})"),
                                **mesh_kw))
    else:
        colors = []
        for fi in tf:
            s = sev[fi]
            c = SEVERITY_COLORS[s] if s else NO_ISSUE_COLOR
            if hl is not None and fi not in hl:
                c = DIM_COLOR
            colors.append(c)
        traces.append(go.Mesh3d(facecolor=colors, **mesh_kw))

    if show_edges:
        xs, ys, zs = _feature_edges(analysis)
        if xs:
            traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#3b3f45", width=2),
                                       hoverinfo="skip", name="edges"))

    # hover markers at face centroids
    cents = np.array([fc.centroid for fc in analysis.faces]) if analysis.faces else np.zeros((0, 3))
    texts = []
    for fc in analysis.faces:
        t = (f"Face {fc.index} ({fc.type})<br>area {fc.area:.2f} mm²<br>draft {fc.draft_deg:.2f}°")
        if np.isfinite(fc.thickness):
            t += f"<br>wall {fc.thickness:.2f} mm"
        if np.isfinite(fc.radius):
            t += f"<br>radius {fc.radius:.2f} mm"
        for line in face_issues.get(fc.index, []):
            t += f"<br><b>{line}</b>"
        texts.append(t)
    if len(cents):
        traces.append(go.Scatter3d(x=cents[:, 0], y=cents[:, 1], z=cents[:, 2], mode="markers",
                                   marker=dict(size=3, color="rgba(40,40,40,0.25)"),
                                   text=texts, hoverinfo="text", name="faces"))

    fig = go.Figure(data=traces)
    bmin, bmax = mesh.bounds
    rng_ = np.maximum(bmax - bmin, 1e-9)
    span = float(rng_.max())
    # explicit aspect ratio (true proportions; flat parts keep a visible depth)
    ar = np.maximum(rng_ / span, 0.08)
    axis = dict(color="#8a8f98", gridcolor="rgba(138,143,152,0.25)", zerolinecolor="rgba(138,143,152,0.4)",
                backgroundcolor="rgba(0,0,0,0)", showbackground=False)
    scene = dict(aspectmode="manual", aspectratio=dict(x=float(ar[0]), y=float(ar[1]), z=float(ar[2])),
                 # fewer ticks on short axes so their labels do not overlap
                 xaxis=dict(axis, title="X mm", nticks=max(2, int(round(7 * ar[0])))),
                 yaxis=dict(axis, title="Y mm", nticks=max(2, int(round(7 * ar[1])))),
                 zaxis=dict(axis, title="Z mm", nticks=max(2, int(round(7 * ar[2])))),
                 camera=dict(eye=dict(x=1.4, y=-1.7, z=1.2)))
    if hl:
        pts = np.array([analysis.faces[i].centroid for i in hl if 0 <= i < n_faces])
        if len(pts):
            # camera coordinates: the scene box is centred on the origin and
            # is ``ar`` wide on each axis (checked in the browser)
            centre = (bmin + bmax) / 2
            c = (pts.mean(axis=0) - centre) / rng_ * ar
            scene["camera"] = dict(
                center=dict(x=float(c[0]), y=float(c[1]), z=float(c[2])),
                eye=dict(x=float(c[0] + 0.55), y=float(c[1] - 0.65), z=float(c[2] + 0.5)),
            )
    fig.update_layout(scene=scene, height=height, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig
