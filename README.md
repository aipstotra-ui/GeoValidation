# GeoValidate

Automated CAD geometry validation with rules and machine learning.

GeoValidate reads a 3D part (STEP, IGES, STL or OBJ) and checks it for topology
errors and manufacturability problems. It reports each problem with its location
on the part, how severe it is, how sure the system is, and a suggested fix. Every
part gets a verdict: **PASS**, **PASS WITH WARNINGS** or **FAIL**.

Each part is checked three ways:

1. **Deterministic rules** measure the geometry: wall thickness by ray casting,
   draft angle, hole-to-edge distance, internal corner radius and watertightness.
   Thresholds come from a YAML file with one profile per manufacturing process.
2. **An XGBoost classifier** predicts which defect class the part belongs to, and
   lists the features that drove the prediction.
3. **An anomaly detector**, trained only on good parts, flags parts that look
   unlike anything it has seen before. It is an Isolation Forest combined with a
   feature-range envelope.

A fusion step merges these three results into one ranked issue list. Users can
accept or dismiss each issue in the web UI, and the verdict updates to match.

This repository contains the working prototype described in the design document:
3 part families, 5 defect types, 3 profiles, a CLI, JSON and HTML reports, and a
Streamlit + Plotly UI.

---

## Quick start

Requires Python 3.12 (tested on Windows 11; the packages below also install on
Linux and macOS).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Trained models are already in `models/`, so validation works straight away.

### Validate a file (CLI)

```bash
python -m geovalidate samples/bracket_thin_wall.step
python -m geovalidate samples/plate_valid.stl --profile cnc_machining
python -m geovalidate part.step --json result.json --html report.html
python -m geovalidate part.step --no-ml          # rules only
```

The exit code is `0` for PASS or PASS WITH WARNINGS, `1` for FAIL and `2` for
input errors, so the CLI can gate a CI pipeline.

Example output:

```
bracket_thin_wall.step  [Injection Molding]  ->  PASS WITH WARNINGS
  Critical 0 · Major 1 · Minor 0 · Info 0   anomaly 1.00
  ISS-01 Major    Thin wall                    faces [1,2,5]  conf 1.00
```

### Web UI

```bash
streamlit run app/streamlit_app.py
```

The UI has four pages:

- **Validate**
  - Upload one or more files (several files become a batch with a summary
    table), or generate a synthetic sample part with a chosen defect.
  - Pick a profile and switch the ML models on or off.
  - Read the verdict, then view the part in 3D. Colour it by issue severity,
    wall thickness or draft angle; "Show in 3D" zooms to an issue's location.
  - Accept, dismiss, reopen or comment on each issue. Changes recompute the
    verdict and are saved.
  - Inspect the ML details: class probabilities, top features, and the features
    behind the anomaly score.
  - Download the JSON result and the stand-alone HTML report.
- **Dashboard**: verdicts and open issues across all saved validations.
- **Models**: test-set metrics, confusion matrix, per-input-type results,
  ablation and held-out-defect experiments.
- **Rules**: edit thresholds, severities or on/off per rule for the current
  session. Permanent changes go in `configs/rules.yaml`.

### Sample parts

`samples/` holds valid and defective parts as STEP, plus STL versions of some.
Regenerate them with:

```bash
python samples/make_samples.py
```

---

## Rules and profiles

All thresholds live in [`configs/rules.yaml`](configs/rules.yaml). A profile lists
only what it changes; anything it does not list keeps the rule default.

| Rule | Checks | Default severity | Injection Molding | CNC Machining | 3D Printing |
|---|---|---|---|---|---|
| TOPO-001 | Closed shell (watertight) | Critical | on | on | on |
| TOPO-002 | No non-manifold edges | Critical | on | on | on |
| TOPO-004 | No sliver faces (< 0.01 mm²) | Minor | on | on | on |
| TOPO-005 | Consistent normal orientation | Major | on | on | on |
| TOPO-006 | No tiny edges (< 0.01 mm) | Minor | on | on | on |
| DFM-101 | Minimum wall thickness | Major | 1.5 mm | 0.8 mm | 0.8 mm |
| DFM-102 | Minimum draft angle (pull +Z) | Major | 1.0° | off | off |
| DFM-103 | Hole centre to edge ≥ k × diameter | Major | 2.0 | 2.0 | off |
| DFM-104 | Internal corner radius | Minor | 0.5 mm | 1.0 mm | 0.5 mm |
| DFM-105 | Hole depth : diameter | Minor | ≤ 10 | ≤ 10 | ≤ 10 |

The verdict is decided by the open (not dismissed) issues:

- any Critical issue → **FAIL**
- any Major issue → **PASS WITH WARNINGS** (or FAIL if `verdict.major_fails: true`)
- otherwise → **PASS**

An ML finding with no matching rule failure becomes an advisory **Info** issue.
It never changes the verdict on its own. ML findings for rules that the profile
turns off are suppressed.

---

## How it works

```
file ─► ingest ─► analyze ─► rules ─┐
        (heal,    (faces,     │     ├─► fusion ─► issues + verdict ─► JSON / HTML / UI
        tessellate) holes,    └► features ─► classifier + anomaly ─┘
                  thickness, draft, creases)
```

| Module | Role |
|---|---|
| `geovalidate/ingest.py` | Reads STEP/IGES with OpenCascade (with shape healing and a healing log) and STL/OBJ with trimesh (vertex welding, repair). B-Rep parts are tessellated with a face id for every triangle. Meshes are segmented into face regions. |
| `geovalidate/analyze.py` | Geometry analysis. Classifies faces (plane/cylinder/cone/…, including canonical-surface recognition for B-spline and revolution faces). Measures wall thickness by Embree ray casting, and draft angle per face and per triangle. Recognises holes (coaxial concave cylinders and cones), measures hole-to-edge distance, and finds concave edges, fillets and their radii. |
| `geovalidate/rules.py` | The rule engine. Each rule returns pass, fail or disabled, with findings (faces, measured value, location). |
| `geovalidate/features.py` | 65 features: size, shape ratios, topology counts, surface-type fractions, thickness and draft distributions, hole and corner statistics, and the input type. |
| `geovalidate/ml.py` | Loads the models. Runs the classifier with per-prediction feature contributions (XGBoost SHAP values) and the anomaly detector, which reports the features furthest outside the normal range. |
| `geovalidate/fusion.py` | Merges rule and ML results into issues. Sets confidence (higher when rule and ML agree), priority, explanations and suggested fixes, then computes the verdict. |
| `geovalidate/pipeline.py` | `validate_file()` end to end, `recompute()` after a review action, and saving results. |
| `geovalidate/report.py`, `viz.py` | JSON and stand-alone HTML report (Plotly is embedded, so it works offline), and the Plotly 3D figure. |
| `training/generate_parts.py` | Parametric generator for plates, L-brackets and boxes, with holes, pockets, ribs, bosses, fillets and draft. |
| `training/inject_defects.py` | Injects each of the 5 defect types. Every injection is confirmed by its rule, and design-rule defects must measure at least 10 % beyond the limit. |
| `training/build_dataset.py` | Builds the labelled dataset. |
| `training/train_models.py` | Trains and evaluates the models and writes `models/`. |

### Exact CAD vs. meshes

STEP and IGES files keep the exact surfaces, so faces, normals and radii are
exact. STL and OBJ files are only triangles, so GeoValidate reconstructs the
structure from them:

- Triangles are grouped into face regions.
- Cylinders and cones are fitted. A fit is accepted only if its residual is
  small and its surface normals agree with the facet normals.
- Draft is measured on the fitted surfaces, not on individual facets.
- Holes are rebuilt from pieces too small to fit on their own.
- Fillet radii are estimated from creases between facets.

Measurements from meshes carry a stated tolerance: draft ±0.3° on surfaces that
could not be fitted, and corner radius ±15 %. A mesh is flagged only when it is
clearly beyond the limit after that tolerance.

---

## Training data and models

There is no public labelled dataset of manufacturability defects, so the models
are trained on synthetic parts.

```bash
python training/build_dataset.py --n 3000 --workers 8   # ~6 min with 15 workers
python training/train_models.py                         # ~5 s
```

Building the dataset works as follows:

- `build_dataset.py` generates `n` valid parts, rotating through the three
  families. Each one must pass every rule.
- It derives one defective copy of each, rotating through the five defect types.
- Every part is written to STEP and read back, which is exactly what the
  validator sees for an upload.
- Every part is also stored as a bare triangle mesh (an STL twin), so the models
  learn both input types.
- Good part, defective copy and their mesh twins share a group id. The 70 / 15 / 15
  train / validation / test split is made by group, so related records never
  appear in two splits.

Output goes to `data/`: `features.csv`, `labels.jsonl`, `dataset_info.json` and
`errors.log`. Parts that cannot take a given defect (for example no room for a
pocket) are logged and re-based.

Label check on the full dataset (3000 parts → 6000 records):

| Input | Good parts flagged by a rule | Defects caught by their rule |
|---|---|---|
| STEP (B-Rep) | 0 / 1500 | 1500 / 1500 |
| STL (mesh) | 0 / 1500 | 1500 / 1500 |

### Results (held-out test split, 900 records)

| | Value |
|---|---|
| Classifier accuracy / macro-F1 | 0.987 / 0.987 |
| Classifier calibration error (ECE) | 0.006 |
| Anomaly detector ROC-AUC (good vs. defective) | 0.990 (Isolation Forest alone: 0.669) |
| Anomaly false-positive rate on good parts | 2.4 % |

| Input | Classifier accuracy | Anomaly ROC-AUC | Anomaly FPR |
|---|---|---|---|
| STEP (B-Rep) | 1.000 | 0.997 | 1.3 % |
| STL (mesh) | 0.973 | 0.977 | 3.6 % |

Per class (F1): valid 0.987, thin wall 1.000, missing draft 0.990, hole near edge
1.000, sharp internal corner 0.947, open shell 1.000.

Ablation on defective vs. good (F1):

| Method | F1 |
|---|---|
| Rules only | 1.000 |
| Classifier only | 0.987 |
| Anomaly detector only | 0.970 |
| Combined (rules or classifier) | 0.993 |

Unknown-defect experiment: the classifier is retrained without one defect type,
and then that type is tested. The table shows the share of those defective parts
flagged by the anomaly detector.

| Held-out type | Classifier alone | Anomaly detector |
|---|---|---|
| thin wall | 0.01 | 1.00 |
| missing draft | 0.03 | 1.00 |
| hole near edge | 0.07 | 1.00 |
| sharp internal corner | 0.12 | 0.83 |
| open shell | 0.00 | 1.00 |

The rules are near-perfect here because the labels come from the same
measurements (the injected defects are confirmed by their rules). The ML models
are there for what rules cannot do:

- rank and explain issues,
- give a second opinion that raises or lowers confidence,
- catch parts that look unusual in ways no rule describes. The anomaly detector
  catches 83–100 % of defect types it has never seen.

All numbers are in [`models/metrics.json`](models/metrics.json) and on the
Models page of the UI.

---

## Tests

```bash
pytest
```

56 tests, about 1 minute:

- **Config:** profile resolution and validation.
- **Rules:** hand-made shapes with known answers for every rule, including
  profile switches.
- **Regression benchmark:** fixed seeds; every family is valid as STEP and as
  STL, and every defect is detected in every family after a STEP round trip
  and as STL.
- **Meshes:** STL/OBJ loading, welding, open and inverted meshes, fitted drafts
  and hole recovery.
- **Fusion and verdict:** fusion logic and verdict rules.
- **End to end:** STEP/STL validation, JSON/HTML reports, `recompute` after a
  dismissal, rules-only mode, and CLI exit codes.

---

## Project layout

```
geovalidate/        core library (ingest, analyze, rules, features, ml, fusion, pipeline, report, viz)
app/                Streamlit UI
configs/rules.yaml  rules and manufacturing profiles
training/           part generator, defect injection, dataset builder, model training
models/             trained classifier, anomaly detector, metrics
samples/            sample STEP/STL parts and the script that makes them
tests/              pytest suite
data/, results/     generated locally (git-ignored)
```

## Limitations

- **Synthetic training data.** The models have only seen three part families
  made by one generator. On real parts the anomaly detector will often
  recommend review because they look unfamiliar. That is by design, but it means
  the ML output is advisory until the models are retrained on real, reviewed
  parts. The rules do not depend on the training data.
- **Mesh tolerances.** STL measurements are approximations (draft ±0.3° on
  unfitted surfaces, radius ±15 %). Very coarse STL exports can hide small
  fillets entirely.
- **Draft** assumes a single pull direction (default +Z, configurable per
  profile). Parting lines and side actions are not modelled.
- **Prototype scope.** Five defect types, three families, single-body parts.
  Assemblies, PMI/tolerances and sheet-metal rules are not covered.
