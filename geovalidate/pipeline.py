"""End-to-end validation: ``validate(file, profile) -> result``.

Ties together ingestion, analysis, rules, features, ML, fusion and the
verdict.  ``validate_file`` returns a :class:`ValidationRun` holding the JSON
result plus the in-memory analysis (needed for the 3D viewer and the HTML
report).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from dataclasses import dataclass

from . import __version__
from .analyze import Analysis, analyze
from .config import RESULTS_DIR, load_config, profile_label, resolve_profile
from .features import extract_features
from .fusion import compute_verdict, count_by_severity, fuse
from .ingest import Geometry, from_shape, load_file
from .ml import ModelError, load_models
from .ml import predict as ml_predict
from .report import to_json

RULES_VERSION = "1.0.0"


@dataclass
class ValidationRun:
    result: dict
    analysis: Analysis
    features: dict


def _job_id(sha: str | None) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"job_{stamp}_{(sha or 'mem')[:6]}"


def validate_geometry(geom: Geometry, profile: str | None = None, config: dict | None = None,
                      use_ml: bool = True, file_label: str | None = None, t_start: float | None = None
                      ) -> ValidationRun:
    from .rules import run_rules

    t0 = t_start if t_start is not None else time.time()
    cfg = config or load_config()
    profile = profile or cfg["default_profile"]
    effective = resolve_profile(cfg, profile)
    pull = effective.get("DFM-102", {}).get("pull_direction", (0, 0, 1))
    ana = analyze(geom, pull_direction=pull)
    rule_results = run_rules(ana, profile=profile, config=cfg)
    feats = extract_features(ana) if pull == (0, 0, 1) or list(pull) == [0, 0, 1] else \
        extract_features(analyze(geom))  # features are always measured for the training pull (+Z)

    ml = None
    ml_error = None
    if use_ml:
        try:
            models = load_models()
            ml = ml_predict(feats, models) if models is not None else None
            if models is None:
                ml_error = "Models not trained yet (run training/train_models.py); rules only."
        except ModelError as exc:
            ml_error = str(exc)
        except Exception as exc:  # never let ML break validation
            ml_error = f"ML inference failed: {exc}"

    plabel = profile_label(cfg, profile)
    issues, notes = fuse(rule_results, ml, geom.healing_log, plabel, effective)
    if ml_error:
        notes.append(ml_error)
    major_fails = bool(cfg.get("verdict", {}).get("major_fails", False))
    verdict = compute_verdict(issues, major_fails)
    anomaly = ml["anomaly"] if ml else None
    review = bool(anomaly and anomaly["review_recommended"])
    if review:
        notes.append("The anomaly detector rates this part as unusual compared with known-good parts: "
                      "review recommended.")
    g = ana.global_props
    result = {
        "job_id": _job_id(geom.file_sha256),
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "file": file_label or geom.name,
        "file_sha256": geom.file_sha256,
        "input_type": "B-Rep (STEP/IGES)" if geom.source == "brep" else "mesh (STL/OBJ)",
        "profile": profile,
        "profile_label": plabel,
        "verdict": verdict,
        "major_fails": major_fails,
        "counts": count_by_severity(issues),
        "anomaly_score": round(anomaly["score"], 4) if anomaly else None,
        "review_recommended": review,
        "classifier": ({"predicted": ml["classifier"]["predicted"],
                        "probabilities": {k: round(v, 4) for k, v in ml["classifier"]["probabilities"].items()}}
                       if ml else None),
        "issues": issues,
        "notes": notes,
        "rules": [{k: r[k] for k in ("rule_id", "name", "category", "severity", "threshold", "unit", "status")}
                  for r in rule_results],
        "ml": ml,
        "healing_log": geom.healing_log,
        "geometry_summary": {
            "volume_mm3": round(g["volume_mm3"], 3),
            "area_mm2": round(g["area_mm2"], 3),
            "bbox_dims": [round(x, 3) for x in g["bbox_dims"]],
            "faces": g["faces"],
            "edges": g["edges"],
            "vertices": g["vertices"],
            "shells": g["shells"],
            "solids": g["solids"],
            "watertight": ana.topology["watertight"],
            "holes": len(ana.holes),
        },
        "versions": {
            "geovalidate": __version__,
            "rules": RULES_VERSION,
            "rules_config": str(cfg.get("version", "")),
            "classifier": ml["classifier"]["version"] if ml else None,
            "anomaly": ml["anomaly"]["version"] if ml else None,
        },
        "processing_time_s": round(time.time() - t0, 2),
    }
    return ValidationRun(result=result, analysis=ana, features=feats)


def validate_file(path: str, profile: str | None = None, config: dict | None = None, use_ml: bool = True,
                  name: str | None = None) -> ValidationRun:
    """Validate a STEP / IGES / STL / OBJ file."""
    t0 = time.time()
    geom = load_file(path, name=name)
    return validate_geometry(geom, profile=profile, config=config, use_ml=use_ml,
                             file_label=name or os.path.basename(path), t_start=t0)


def validate_shape(shape, name: str = "part", profile: str | None = None, config: dict | None = None,
                   use_ml: bool = True) -> ValidationRun:
    """Validate an in-memory CadQuery shape (same healing as a loaded file)."""
    t0 = time.time()
    geom = from_shape(shape, name=name, heal=True)
    return validate_geometry(geom, profile=profile, config=config, use_ml=use_ml, file_label=name, t_start=t0)


def recompute(result: dict) -> dict:
    """Recompute counts and verdict after issues were accepted / dismissed."""
    result["counts"] = count_by_severity(result["issues"])
    result["verdict"] = compute_verdict(result["issues"], result.get("major_fails", False))
    return result


def save_result(result: dict, results_dir: str = RESULTS_DIR) -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{result['job_id']}.json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_json(result))
    return path


def load_results(results_dir: str = RESULTS_DIR, limit: int = 200) -> list:
    if not os.path.isdir(results_dir):
        return []
    files = sorted((f for f in os.listdir(results_dir) if f.endswith(".json")), reverse=True)[:limit]
    out = []
    for f in files:
        try:
            with open(os.path.join(results_dir, f), "r", encoding="utf-8") as fh:
                out.append(json.load(fh))
        except (OSError, json.JSONDecodeError):
            continue
    return out
