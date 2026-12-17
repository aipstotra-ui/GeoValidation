"""Module 11-12: train and evaluate the models, write them to models/.

* Model A - XGBoost part classifier over {valid, 5 defect types}
* Model B - anomaly detector (Isolation Forest + feature envelope) trained on
  good parts only, one per input type (exact B-Rep / bare mesh)

Evaluation (all on the held-out test split, which is split by source part):
per-class precision / recall / F1, confusion matrix, calibration (ECE,
Brier), anomaly ROC-AUC, an ablation of rules vs. ML vs. combined, and a
held-out-defect experiment that retrains the classifier without one defect
type to show what the anomaly detector catches on its own.

Usage::

    python training/train_models.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler  # noqa: E402

from geovalidate import CLASSES, DEFECT_TYPES  # noqa: E402
from geovalidate.config import DATA_DIR, MODELS_DIR  # noqa: E402
from geovalidate.features import FEATURE_NAMES  # noqa: E402
from geovalidate.ml import (  # noqa: E402
    ANOMALY_FILE,
    ANOMALY_THRESHOLD,
    CLASSIFIER_FILE,
    META_FILE,
    anomaly_components,
    anomaly_model_for,
    anomaly_score,
    envelope_excess,
)

CLASSIFIER_VERSION = "0.2.0"
ANOMALY_VERSION = "0.2.0"
INPUT_TYPES = ("brep", "mesh")
SEED = 42

XGB_PARAMS = dict(
    max_depth=4,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.8,
    min_child_weight=1.0,
    reg_lambda=1.0,
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=SEED,
    n_jobs=4,
)


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=y.max() + 1).astype(float)
    w = len(y) / (np.count_nonzero(counts) * np.where(counts > 0, counts, 1))
    return w[y]


def fit_classifier(X, y, n_estimators, num_class, X_val=None, y_val=None):
    params = dict(XGB_PARAMS, num_class=num_class, n_estimators=n_estimators)
    if X_val is not None:
        params["early_stopping_rounds"] = 40
        clf = xgb.XGBClassifier(**params)
        clf.fit(X, y, sample_weight=class_weights(y), eval_set=[(X_val, y_val)], verbose=False)
    else:
        clf = xgb.XGBClassifier(**params)
        clf.fit(X, y, sample_weight=class_weights(y), verbose=False)
    return clf


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - cf)
        table.append({"bin": [round(lo, 2), round(hi, 2)], "count": int(m.sum()),
                      "accuracy": round(float(acc), 4), "confidence": round(float(cf), 4)})
    return float(ece), table


def fit_anomaly(Xg: np.ndarray, Xgv: np.ndarray) -> dict:
    """Isolation Forest + feature envelope on good parts, calibrated on good validation parts."""
    scaler = StandardScaler().fit(Xg)
    iforest = IsolationForest(n_estimators=300, max_samples="auto", contamination="auto", random_state=SEED)
    iforest.fit(scaler.transform(Xg))
    raw_if_va = -iforest.score_samples(scaler.transform(Xgv))
    env_lo = np.percentile(Xg, 0.5, axis=0)
    env_hi = np.percentile(Xg, 99.5, axis=0)
    q1, q3 = np.percentile(Xg, [25, 75], axis=0)
    env_scale = np.maximum.reduce([(q3 - q1) / 1.349, 0.01 * np.abs(np.median(Xg, axis=0)),
                                   np.full(Xg.shape[1], 1e-3)])
    raw_env_va = np.log1p(envelope_excess(Xgv, env_lo, env_hi, env_scale).max(axis=1))
    model = {
        "iforest": iforest,
        "scaler": scaler,
        "if_threshold": float(np.percentile(raw_if_va, 95)),
        "if_scale": float(max(np.std(raw_if_va), 1e-6)),
        "env_lo": env_lo,
        "env_hi": env_hi,
        "env_scale": env_scale,
        "env_threshold": float(np.percentile(raw_env_va, 95)),
        "env_scale_z": float(max(np.std(raw_env_va), 0.1)),
        "combined_threshold": 0.0,
    }
    z_va, _, _, _ = anomaly_components(model, Xgv)
    model["combined_threshold"] = float(np.percentile(z_va, 95))
    return model


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / max(len(y_true), 1), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--out", default=MODELS_DIR)
    args = ap.parse_args(argv)
    t0 = time.time()

    df = pd.read_csv(os.path.join(args.data, "features.csv"), keep_default_na=False)
    info_path = os.path.join(args.data, "dataset_info.json")
    dataset_info = json.load(open(info_path, encoding="utf-8")) if os.path.isfile(info_path) else {}
    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing:
        raise SystemExit(f"features.csv is missing columns {missing}; rebuild the dataset.")
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    if df["y"].isna().any():
        raise SystemExit(f"unknown labels: {sorted(set(df.loc[df['y'].isna(), 'label']))}")
    df["y"] = df["y"].astype(int)
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df["y"].to_numpy()
    sp = df["split"].to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    print(f"Parts: train {tr.sum()}, val {va.sum()}, test {te.sum()}")
    if len(set(y[tr])) < len(CLASSES):
        raise SystemExit("Training split does not contain every class; build a larger dataset.")

    # ---------------- Model A: classifier ----------------
    probe = fit_classifier(X[tr], y[tr], 600, len(CLASSES), X[va], y[va])
    best_n = int(getattr(probe, "best_iteration", 599)) + 1
    best_n = max(best_n, 20)
    clf = fit_classifier(X[tr], y[tr], best_n, len(CLASSES))
    probs_te = clf.predict_proba(X[te])
    pred_te = probs_te.argmax(axis=1)
    labels_idx = list(range(len(CLASSES)))
    prec, rec, f1, sup = precision_recall_fscore_support(y[te], pred_te, labels=labels_idx, average=None, zero_division=0)
    per_class = {
        CLASSES[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                     "f1": round(float(f1[i]), 4), "support": int(sup[i])}
        for i in labels_idx
    }
    cm = confusion_matrix(y[te], pred_te, labels=labels_idx)
    ece, reliability = expected_calibration_error(probs_te, y[te])
    onehot = np.eye(len(CLASSES))[y[te]]
    brier = float(np.mean(np.sum((probs_te - onehot) ** 2, axis=1)))
    by_family = {}
    for fam in sorted(df["family"].unique()):
        m = te & (df["family"].to_numpy() == fam)
        if m.any():
            by_family[fam] = round(float(accuracy_score(y[m], clf.predict_proba(X[m]).argmax(axis=1))), 4)
    gain = clf.get_booster().get_score(importance_type="gain")
    importance = sorted(
        ((FEATURE_NAMES[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k, float(v))
         for k, v in gain.items()),
        key=lambda kv: -kv[1],
    )[:20]

    # ---------------- Model B: anomaly detectors (one per input type) ----------------
    is_mesh = df["input_type"].to_numpy() == "mesh" if "input_type" in df.columns else np.zeros(len(df), bool)
    by_input = {}
    for t in INPUT_TYPES:
        m_t = is_mesh if t == "mesh" else ~is_mesh
        if (tr & (y == 0) & m_t).sum() >= 20 and (va & (y == 0) & m_t).sum() >= 5:
            by_input[t] = fit_anomaly(X[tr & (y == 0) & m_t], X[va & (y == 0) & m_t])
    if not by_input:
        raise SystemExit("Not enough good parts to fit the anomaly detector.")
    anomaly_model = {"by_input": by_input}

    def ascore(Xm, mesh_mask=None):
        mesh_mask = Xm[:, FEATURE_NAMES.index("input_is_mesh")] > 0.5 if mesh_mask is None else mesh_mask
        out = np.zeros(len(Xm))
        for flag in (False, True):
            m = mesh_mask == flag
            if m.any():
                out[m] = anomaly_score(anomaly_model_for(anomaly_model, flag), Xm[m])
        return out

    def if_only_score(Xm):
        mesh_mask = Xm[:, FEATURE_NAMES.index("input_is_mesh")] > 0.5
        out = np.zeros(len(Xm))
        for flag in (False, True):
            m = mesh_mask == flag
            if m.any():
                am = anomaly_model_for(anomaly_model, flag)
                out[m] = -am["iforest"].score_samples(am["scaler"].transform(Xm[m]))
        return out

    a_te = ascore(X[te])
    is_def_te = (y[te] != 0).astype(int)
    auc = float(roc_auc_score(is_def_te, a_te)) if len(set(is_def_te)) == 2 else float("nan")
    flagged = (a_te > ANOMALY_THRESHOLD).astype(int)
    per_defect_anomaly = {}
    for i, cls in enumerate(CLASSES):
        m = y[te] == i
        if m.any():
            per_defect_anomaly[cls] = round(float(flagged[m].mean()), 4)
    # Isolation Forest alone, for comparison
    if_only = if_only_score(X[te])
    auc_if_only = float(roc_auc_score(is_def_te, if_only)) if len(set(is_def_te)) == 2 else float("nan")

    # ---------------- per input type ----------------
    by_input_type = {}
    mesh_te = is_mesh[te]
    for t in INPUT_TYPES:
        m = mesh_te if t == "mesh" else ~mesh_te
        if not m.any():
            continue
        good_m = m & (y[te] == 0)
        by_input_type[t] = {
            "test_records": int(m.sum()),
            "classifier_accuracy": round(float(accuracy_score(y[te][m], pred_te[m])), 4),
            "classifier_macro_f1": round(float(f1_score(y[te][m], pred_te[m], average="macro")), 4),
            "anomaly_roc_auc": round(float(roc_auc_score(is_def_te[m], a_te[m])), 4)
            if len(set(is_def_te[m])) == 2 else None,
            "anomaly_false_positive_rate": round(float(flagged[good_m].mean()), 4) if good_m.any() else None,
            "rules_flag_rate_on_defective": round(float(
                (df.loc[te, "failed_rules"].astype(str).str.len() > 0).to_numpy()[m & (y[te] != 0)].mean()), 4),
            "rules_flag_rate_on_good": round(float(
                (df.loc[te, "failed_rules"].astype(str).str.len() > 0).to_numpy()[good_m].mean()), 4),
        }

    # ---------------- Ablation: rules vs ML vs combined ----------------
    rules_flag = (df.loc[te, "failed_rules"].astype(str).str.len() > 0).to_numpy().astype(int)
    clf_flag = (pred_te != 0).astype(int)
    ablation = {
        "rules_only": binary_metrics(is_def_te, rules_flag),
        "classifier_only": binary_metrics(is_def_te, clf_flag),
        "anomaly_only": binary_metrics(is_def_te, flagged),
        "ml_only (classifier or anomaly)": binary_metrics(is_def_te, clf_flag | flagged),
        "combined (rules or classifier)": binary_metrics(is_def_te, rules_flag | clf_flag),
        "note": "Rules are exact on synthetic parts by construction: every good part was verified to pass "
                "and every defect was confirmed by its rule. Real-world files will score lower.",
    }

    # ---------------- Held-out defect types ----------------
    held_out = {}
    for d in DEFECT_TYPES:
        di = CLASSES.index(d)
        keep_classes = [c for c in range(len(CLASSES)) if c != di]
        remap = {c: k for k, c in enumerate(keep_classes)}
        m_tr = tr & (y != di)
        y_tr = np.array([remap[c] for c in y[m_tr]])
        sub = fit_classifier(X[m_tr], y_tr, best_n, len(keep_classes))
        m_te = te & (y == di)
        if not m_te.any():
            continue
        sub_pred = sub.predict_proba(X[m_te]).argmax(axis=1)
        caught_clf = float((np.array(keep_classes)[sub_pred] != 0).mean())
        an = ascore(X[m_te]) > ANOMALY_THRESHOLD
        held_out[d] = {
            "test_parts": int(m_te.sum()),
            "classifier_without_this_class_flags_defective": round(caught_clf, 4),
            "anomaly_detector_flags": round(float(an.mean()), 4),
            "either": round(float(((np.array(keep_classes)[sub_pred] != 0) | an).mean()), 4),
        }

    # ---------------- save ----------------
    os.makedirs(args.out, exist_ok=True)
    clf.get_booster().save_model(os.path.join(args.out, CLASSIFIER_FILE))
    joblib.dump(anomaly_model, os.path.join(args.out, ANOMALY_FILE))
    now = dt.datetime.now().isoformat(timespec="seconds")
    meta = {
        "classes": CLASSES,
        "feature_names": FEATURE_NAMES,
        "classifier_version": CLASSIFIER_VERSION,
        "anomaly_version": ANOMALY_VERSION,
        "trained_at": now,
        "n_estimators": best_n,
        "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "n_jobs"},
        "anomaly": {"method": "isolation_forest + feature_envelope", "score_threshold": ANOMALY_THRESHOLD,
                    "detectors": sorted(by_input),
                    "calibration": "0.5 = 95th percentile of good validation parts of the same input type"},
        "dataset": {k: v for k, v in dataset_info.items() if k != "feature_names"},
        "library_versions": {"xgboost": xgb.__version__, "scikit-learn": __import__("sklearn").__version__},
    }
    with open(os.path.join(args.out, META_FILE), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    metrics = {
        "trained_at": now,
        "classifier_version": CLASSIFIER_VERSION,
        "anomaly_version": ANOMALY_VERSION,
        "splits": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "classifier": {
            "accuracy": round(float(accuracy_score(y[te], pred_te)), 4),
            "macro_f1": round(float(f1_score(y[te], pred_te, average="macro")), 4),
            "per_class": per_class,
            "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
            "calibration": {"ece": round(ece, 4), "brier": round(brier, 4), "reliability": reliability},
            "accuracy_by_family": by_family,
            "top_features_by_gain": [{"feature": k, "gain": round(v, 3)} for k, v in importance],
            "n_estimators": best_n,
        },
        "anomaly": {
            "roc_auc": round(auc, 4),
            "roc_auc_isolation_forest_alone": round(auc_if_only, 4),
            "method": "isolation_forest + feature_envelope",
            "false_positive_rate_on_good": per_defect_anomaly.get("valid"),
            "flag_rate_by_class": per_defect_anomaly,
        },
        "by_input_type": by_input_type,
        "ablation_test_split": ablation,
        "held_out_defect_types": held_out,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"Classifier: accuracy {metrics['classifier']['accuracy']:.3f}, macro F1 "
          f"{metrics['classifier']['macro_f1']:.3f}, ECE {ece:.3f} ({best_n} trees)")
    for cls, m in per_class.items():
        print(f"  {cls:24s} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  n={m['support']}")
    print(f"Anomaly detector: ROC-AUC {auc:.3f} (Isolation Forest alone {auc_if_only:.3f}), false-positive rate on good parts "
          f"{per_defect_anomaly.get('valid', float('nan')):.3f}")
    for t, v in by_input_type.items():
        print(f"  {t:5s} records {v['test_records']}: classifier acc {v['classifier_accuracy']:.3f}, anomaly AUC "
              f"{v['anomaly_roc_auc']}, anomaly FPR {v['anomaly_false_positive_rate']}, "
              f"rules flag good {v['rules_flag_rate_on_good']:.3f} / defective {v['rules_flag_rate_on_defective']:.3f}")
    print("Ablation (defective vs good, test split):")
    for k, v in ablation.items():
        if isinstance(v, dict):
            print(f"  {k:34s} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}")
    print("Held-out defect types (classifier retrained without the type):")
    for d, v in held_out.items():
        print(f"  {d:24s} classifier {v['classifier_without_this_class_flags_defective']:.2f}  "
              f"anomaly {v['anomaly_detector_flags']:.2f}  either {v['either']:.2f}")
    print(f"Saved models and metrics to {args.out} ({metrics['seconds']}s)")


if __name__ == "__main__":
    main()
