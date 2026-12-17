"""Module 6: Results fusion & explainability.

Merges rule findings, ML findings and healing notes into one issue list,
de-duplicates rule/ML agreement, scores every issue (confidence, severity,
priority), attaches a plain-English explanation and a suggested fix, and
computes the verdict.
"""

from __future__ import annotations

from .config import SEVERITIES, SEVERITY_WEIGHT

# rule confidence: exact measurements are trusted, sampled ones slightly less
RULE_CONFIDENCE = {
    "TOPO-001": 0.97, "TOPO-002": 0.97, "TOPO-004": 0.9, "TOPO-005": 0.95, "TOPO-006": 0.9,
    "DFM-101": 0.9, "DFM-102": 0.95, "DFM-103": 0.93, "DFM-104": 0.9, "DFM-105": 0.95,
}

DEFECT_TO_RULE = {
    "open_shell": "TOPO-001",
    "thin_wall": "DFM-101",
    "missing_draft": "DFM-102",
    "hole_near_edge": "DFM-103",
    "sharp_internal_corner": "DFM-104",
}

TITLES = {
    "open_shell": "Open shell",
    "non_manifold": "Non-manifold edges",
    "sliver_face": "Sliver faces",
    "flipped_normal": "Inconsistent face orientation",
    "tiny_edge": "Tiny edges",
    "thin_wall": "Thin wall",
    "missing_draft": "Missing draft",
    "hole_near_edge": "Hole too close to edge",
    "sharp_internal_corner": "Sharp internal corner",
    "deep_hole": "Deep hole",
    "healed": "File needed healing",
}

FIXES = {
    "open_shell": "Close the gap: re-create or sew the missing face(s) so the shell is watertight, then export a solid.",
    "non_manifold": "Separate or merge the bodies so that every edge joins exactly two faces.",
    "sliver_face": "Remove the tiny faces by merging them into their neighbours or rebuilding the feature.",
    "flipped_normal": "Re-orient the faces so that every normal points out of the material.",
    "tiny_edge": "Remove or merge the tiny edges (often left behind by booleans or file translation).",
    "thin_wall": "Increase the wall thickness to at least {threshold:g} mm or add a supporting rib.",
    "missing_draft": "Add at least {threshold:g}° of draft to walls that run along the pull direction.",
    "hole_near_edge": "Move the hole away from the edge (centre at least {required} mm from it) or reduce its diameter.",
    "sharp_internal_corner": "Add a fillet of at least {threshold:g} mm to internal corners; cutters cannot make "
                             "sharp inside corners and they concentrate stress.",
    "deep_hole": "Reduce the hole depth, increase its diameter, or make it from both sides.",
    "healed": "Repair the source model so that it exports cleanly.",
}

# fixes for ML-only findings, which have no measured value to quote
ML_FIXES = {
    "open_shell": "Check that the model is a closed solid (no missing or unsewn faces).",
    "thin_wall": "Check wall thicknesses against the profile minimum; thicken thin walls or add ribs.",
    "missing_draft": "Check that walls running along the pull direction have draft.",
    "hole_near_edge": "Check hole positions; keep hole centres about two diameters from edges.",
    "sharp_internal_corner": "Check internal corners and add fillets where they are sharp.",
}


def _fmt_faces(faces, limit=8):
    if not faces:
        return "the part"
    shown = ", ".join(str(f) for f in faces[:limit])
    more = f" (+{len(faces) - limit} more)" if len(faces) > limit else ""
    return f"face{'s' if len(faces) > 1 else ''} {shown}{more}"


def explain_rule(rule: dict, finding: dict, profile_label: str) -> tuple[str, str]:
    """(explanation, suggested_fix) for one rule finding."""
    rid = rule["rule_id"]
    m = finding.get("measured")
    thr = rule.get("threshold")
    d = finding.get("detail", {})
    faces = finding.get("faces", [])
    dtype = rule["defect_type"]
    fix_args = {"threshold": thr if isinstance(thr, (int, float)) else 0, "required": d.get("required_mm", "?")}
    if rid == "TOPO-001":
        text = (f"The surface is not closed: {int(m)} open edge(s) border {_fmt_faces(faces)}. "
                "The part does not enclose a volume, which breaks meshing, simulation, CAM and 3D printing.")
    elif rid == "TOPO-002":
        text = f"{int(m)} edge(s) are shared by more than two faces around {_fmt_faces(faces)}; a valid solid needs exactly two."
    elif rid == "TOPO-004":
        text = (f"{d.get('count', len(faces))} face(s) are smaller than {thr:g} mm² "
                f"(smallest {m:.4f} mm²): {_fmt_faces(faces)}.")
    elif rid == "TOPO-005":
        if d.get("kind") == "inverted":
            text = "All face normals point into the material (the solid is inside-out)."
        else:
            text = f"Neighbouring faces disagree about which side is outside around {_fmt_faces(faces)}."
    elif rid == "TOPO-006":
        text = f"{d.get('count', 1)} edge(s) are shorter than {thr:g} mm (shortest {m:.4f} mm) near {_fmt_faces(faces)}."
    elif rid == "DFM-101":
        text = (f"Wall is {m:.2f} mm at face {d.get('thinnest_face')}, below the {thr:g} mm minimum for "
                f"{profile_label}. Affected: {_fmt_faces(faces)}.")
    elif rid == "DFM-102":
        pull = d.get("pull_direction", [0, 0, 1])
        text = (f"{len(faces)} face(s) have less than {thr:g}° draft relative to the pull direction "
                f"{[round(v, 3) for v in pull]} (lowest {m:.2f}°, face {d.get('worst_face')}). "
                "Walls without draft stick in the mold and scrape on ejection.")
    elif rid == "DFM-103":
        text = (f"Hole Ø{d.get('diameter_mm', 0):.2f} mm is {d.get('edge_distance_mm', 0):.2f} mm from the nearest "
                f"edge ({m:.2f}× its diameter); at least {thr:g}× ({d.get('required_mm', 0):.2f} mm) is required.")
    elif rid == "DFM-104":
        parts = []
        if d.get("sharp_edges"):
            parts.append(f"{d['sharp_edges']} sharp internal edge(s)")
        if d.get("small_fillets"):
            parts.append(f"{d['small_fillets']} internal fillet(s) below the minimum")
        text = (f"{' and '.join(parts) or 'Internal corners'} found; the smallest internal corner radius is "
                f"{m:.2f} mm, below the {thr:g} mm minimum for {profile_label}.")
    elif rid == "DFM-105":
        text = (f"Hole Ø{d.get('diameter_mm', 0):.2f} mm is {d.get('depth_mm', 0):.2f} mm deep "
                f"(depth:diameter {m:.1f}:1, maximum {thr:g}:1).")
    else:
        text = f"{rule['name']} failed (measured {m}, threshold {thr})."
    fix = FIXES.get(dtype, "Review the highlighted geometry.").format(**fix_args)
    return text, fix


def _downgrade(sev: str) -> str:
    i = SEVERITIES.index(sev)
    return SEVERITIES[min(i + 1, len(SEVERITIES) - 1)]


def _ml_evidence(classifier: dict) -> str:
    tops = classifier.get("top_features") or []
    bits = [f"{t['feature']} = {t['value']:.3g}" for t in tops[:3]]
    return ("Main evidence: " + ", ".join(bits) + ".") if bits else ""


def compute_verdict(issues: list, major_fails: bool = False) -> str:
    """Verdict from open (not dismissed) issues."""
    sev = {i["severity"] for i in issues if i.get("status", "open") != "dismissed"}
    if "Critical" in sev:
        return "FAIL"
    if "Major" in sev:
        return "FAIL" if major_fails else "PASS WITH WARNINGS"
    return "PASS"


def count_by_severity(issues: list) -> dict:
    counts = {s: 0 for s in SEVERITIES}
    for i in issues:
        if i.get("status", "open") != "dismissed":
            counts[i["severity"]] += 1
    return counts


def fuse(rule_results: list, ml: dict | None, healing_log: list, profile_label: str,
         effective_rules: dict) -> tuple[list, list]:
    """Merge everything into a sorted issue list.

    Returns (issues, notes) where notes are ML observations that were not
    turned into issues (e.g. suppressed because the profile disables the rule).
    """
    issues: list[dict] = []
    notes: list[str] = []
    by_rule: dict[str, list] = {}

    for r in rule_results:
        if r["status"] != "fail":
            continue
        for fd in r["findings"]:
            text, fix = explain_rule(r, fd, profile_label)
            issue = {
                "source": f"rule:{r['rule_id']}",
                "rule_id": r["rule_id"],
                "type": r["defect_type"],
                "title": TITLES.get(r["defect_type"], r["name"]),
                "category": r["category"],
                "severity": r["severity"],
                "faces": fd["faces"],
                "location_mm": fd.get("location"),
                "measured_value": None if fd.get("measured") is None else round(float(fd["measured"]), 4),
                "threshold": r.get("threshold"),
                "unit": r.get("unit", ""),
                "confidence": RULE_CONFIDENCE.get(r["rule_id"], 0.9),
                "explanation": text,
                "suggested_fix": fix,
                "status": "open",
            }
            issues.append(issue)
            by_rule.setdefault(r["rule_id"], []).append(issue)

    for entry in healing_log:
        issues.append({
            "source": "ingest:healing",
            "rule_id": None,
            "type": "healed",
            "title": TITLES["healed"],
            "category": "topology",
            "severity": "Info",
            "faces": [],
            "location_mm": None,
            "measured_value": None,
            "threshold": None,
            "unit": "",
            "confidence": 1.0,
            "explanation": f"The original file contained a defect that was repaired on import: {entry['detail']}",
            "suggested_fix": FIXES["healed"],
            "status": "open",
        })

    if ml is not None:
        clf = ml["classifier"]
        pred = clf["predicted"]
        p = clf["confidence"]
        if pred != "valid" and p >= 0.5:
            rid = DEFECT_TO_RULE.get(pred)
            rule = next((r for r in rule_results if r["rule_id"] == rid), None)
            title = TITLES.get(pred, pred)
            evidence = _ml_evidence(clf)
            if rule is not None and rule["status"] == "fail":
                for issue in by_rule.get(rid, []):
                    issue["source"] += " + ml:part_classifier"
                    issue["confidence"] = round(1 - (1 - issue["confidence"]) * (1 - p), 4)
                    issue["ml_probability"] = round(p, 4)
                    issue["explanation"] += f" The ML classifier agrees ({p:.0%} {title.lower()})."
            elif rule is not None and rule["status"] == "disabled":
                notes.append(f"ML classifier suggests '{title}' ({p:.0%}), but {rid} is disabled in this profile.")
            else:
                base = effective_rules.get(rid, {}).get("severity", "Minor") if rid else "Minor"
                if rule is not None and rule["status"] == "pass":
                    sev = "Info"
                    text = (f"The ML classifier sees a pattern typical of '{title}' ({p:.0%}), but the measured "
                            f"values satisfy {rid} for {profile_label}. {evidence}")
                else:
                    sev = _downgrade(base)
                    text = (f"The ML classifier suspects '{title}' ({p:.0%}); no rule could confirm it for this "
                            f"input, so review the part. {evidence}")
                issues.append({
                    "source": "ml:part_classifier",
                    "rule_id": rid,
                    "type": pred,
                    "title": f"{title} (ML)",
                    "category": "manufacturability" if rid and rid.startswith("DFM") else "topology",
                    "severity": sev,
                    "faces": [],
                    "location_mm": None,
                    "measured_value": None,
                    "threshold": None,
                    "unit": "",
                    "confidence": round(p, 4),
                    "ml_probability": round(p, 4),
                    "explanation": text,
                    "suggested_fix": ML_FIXES.get(pred, "Review the part."),
                    "status": "open",
                })

    for i in issues:
        i["priority"] = round(SEVERITY_WEIGHT[i["severity"]] * i["confidence"], 4)
    issues.sort(key=lambda i: (-i["priority"], SEVERITIES.index(i["severity"])))
    for k, i in enumerate(issues, 1):
        i["issue_id"] = f"ISS-{k:02d}"
    ordered = []
    keys = ["issue_id", "source", "rule_id", "type", "title", "category", "severity", "faces", "location_mm",
            "measured_value", "threshold", "unit", "confidence", "ml_probability", "priority", "explanation",
            "suggested_fix", "status"]
    for i in issues:
        ordered.append({k: i.get(k) for k in keys if k in i or k == "ml_probability"})
    return ordered, notes
