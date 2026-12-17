"""Module 5: ML engine (inference).

Two models, both trained on synthetic data by ``training/train_models.py``:

* **Model A - part classifier** (XGBoost): valid / defect-category
  probabilities from the global feature vector, explained with per-feature
  SHAP contributions (XGBoost's built-in ``pred_contribs``).
* **Model B - anomaly detector** (Isolation Forest + feature envelope):
  trained on good parts only; scores how unusual a part is.  The score is
  mapped to 0-1 so that the 95th percentile of good validation parts sits at
  0.5 (see :func:`anomaly_components`).  "Normal" looks different for exact
  CAD (B-Rep) input and for bare meshes, so one detector is fitted per input
  type and the one matching the input is used.

If the model files are missing the pipeline still runs, rules only.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .config import MODELS_DIR
from .features import FEATURE_NAMES, feature_vector

CLASSIFIER_FILE = "classifier.json"
ANOMALY_FILE = "anomaly.joblib"
META_FILE = "model_meta.json"
ANOMALY_THRESHOLD = 0.5  # on the normalised 0-1 scale


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -50, 50)))


def envelope_excess(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-feature distance outside the good-part range, in robust-scale units."""
    X = np.atleast_2d(X)
    below = np.clip(lo - X, 0, None)
    above = np.clip(X - hi, 0, None)
    return (below + above) / scale


def anomaly_components(model: dict, X: np.ndarray):
    """Combined anomaly z-value and per-feature envelope excess.

    Two detectors, both fitted on good parts only:

    * Isolation Forest on standardised features (multivariate oddness);
    * a feature envelope: how far any feature leaves the range seen on good
      parts.  This catches defects that show up in a feature that never
      varies on good parts (e.g. open edges), which Isolation Forest cannot
      split on.

    Each is turned into a z-value relative to its own 95th percentile on good
    validation parts; the combined value is the larger of the two, shifted by
    the combined 95th percentile.  ``sigmoid(z)`` is the 0-1 anomaly score.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    raw_if = -model["iforest"].score_samples(model["scaler"].transform(X))
    z_if = (raw_if - model["if_threshold"]) / model["if_scale"]
    excess = envelope_excess(X, model["env_lo"], model["env_hi"], model["env_scale"])
    raw_env = np.log1p(excess.max(axis=1))
    z_env = (raw_env - model["env_threshold"]) / model["env_scale_z"]
    z = np.maximum(z_if, z_env) - model.get("combined_threshold", 0.0)
    return z, excess, z_if, z_env


def anomaly_model_for(anomaly_models: dict, is_mesh: bool) -> dict:
    """The detector for an input type (``{"by_input": {"brep", "mesh"}}``)."""
    by = anomaly_models.get("by_input")
    if by is None:  # single detector
        return anomaly_models
    return by["mesh" if is_mesh and "mesh" in by else "brep"]


def anomaly_score(model: dict, X: np.ndarray) -> np.ndarray:
    """0-1 anomaly score (0.5 = 95th percentile of good validation parts)."""
    return _sigmoid(anomaly_components(model, X)[0])


@dataclass
class Models:
    booster: object
    classes: list
    anomaly: dict
    meta: dict


class ModelError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _load(models_dir: str, mtime_key: float) -> Models:
    import joblib
    import xgboost as xgb

    with open(os.path.join(models_dir, META_FILE), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("feature_names") != FEATURE_NAMES:
        raise ModelError("Saved models were trained on a different feature set; retrain them.")
    booster = xgb.Booster()
    booster.load_model(os.path.join(models_dir, CLASSIFIER_FILE))
    anomaly = joblib.load(os.path.join(models_dir, ANOMALY_FILE))
    return Models(booster=booster, classes=meta["classes"], anomaly=anomaly, meta=meta)


def models_available(models_dir: str = MODELS_DIR) -> bool:
    return all(os.path.isfile(os.path.join(models_dir, f)) for f in (CLASSIFIER_FILE, ANOMALY_FILE, META_FILE))


def load_models(models_dir: str = MODELS_DIR) -> Models | None:
    """Load (cached) models, or None if they have not been trained yet."""
    if not models_available(models_dir):
        return None
    key = max(os.path.getmtime(os.path.join(models_dir, f)) for f in (CLASSIFIER_FILE, ANOMALY_FILE, META_FILE))
    return _load(os.path.abspath(models_dir), key)


def classify(models: Models, x: np.ndarray, top_k: int = 4) -> dict:
    import xgboost as xgb

    dm = xgb.DMatrix(x.reshape(1, -1))
    probs = models.booster.predict(dm).reshape(-1)
    k = int(np.argmax(probs))
    contribs = np.asarray(models.booster.predict(dm, pred_contribs=True))
    if contribs.ndim == 3:  # (n, classes, features + bias)
        c = contribs[0, k, :-1]
    else:  # older layout: (n, classes * (features + 1))
        nf = len(FEATURE_NAMES) + 1
        c = contribs.reshape(len(models.classes), nf)[k, :-1]
    order = np.argsort(-np.abs(c))[:top_k]
    top = [{"feature": FEATURE_NAMES[i], "value": float(x[i]), "contribution": float(c[i])} for i in order]
    return {
        "predicted": models.classes[k],
        "confidence": float(probs[k]),
        "probabilities": {cls: float(p) for cls, p in zip(models.classes, probs)},
        "top_features": top,
        "version": models.meta.get("classifier_version"),
    }


def anomaly(models: Models, x: np.ndarray, top_k: int = 3) -> dict:
    is_mesh = bool(x[FEATURE_NAMES.index("input_is_mesh")] > 0.5)
    a = anomaly_model_for(models.anomaly, is_mesh)
    z, excess, z_if, z_env = anomaly_components(a, x.reshape(1, -1))
    score = float(_sigmoid(z[0]))
    ex = excess[0]
    order = [int(i) for i in np.argsort(-ex)[:top_k] if ex[i] > 0]
    deviations = [{
        "feature": FEATURE_NAMES[i],
        "value": float(x[i]),
        "normal_range": [float(a["env_lo"][i]), float(a["env_hi"][i])],
        "excess": float(ex[i]),
    } for i in order]
    return {
        "score": score,
        "threshold": ANOMALY_THRESHOLD,
        "review_recommended": bool(score > ANOMALY_THRESHOLD),
        "isolation_forest_z": float(z_if[0]),
        "envelope_z": float(z_env[0]),
        "top_deviations": deviations,
        "detector": "mesh" if is_mesh else "brep",
        "version": models.meta.get("anomaly_version"),
    }


def predict(features: dict, models: Models | None = None) -> dict | None:
    """Run both models on one feature dict; None if no models are available."""
    models = models or load_models()
    if models is None:
        return None
    x = feature_vector(features)
    return {"classifier": classify(models, x), "anomaly": anomaly(models, x)}
