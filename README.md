# GeoValidate

**Catch manufacturing problems in a CAD part before it goes to the shop.**

Give GeoValidate a STEP, IGES, STL or OBJ file and it reports what's wrong with
it: walls too thin to mold, faces with no draft, holes drilled too close to an
edge, sharp internal corners a cutter can't reach, or a model that isn't even
closed. Every finding comes with where it is on the part, how sure we are, and
what to do about it. The part ends up with a simple verdict: **PASS**,
**PASS WITH WARNINGS** or **FAIL**.

![Validating a plate with a hole too close to the edge](docs/images/validate.png)

*A plate with a hole too close to its edge. The rule measured the distance, the
ML classifier agrees, and "Show in 3D" zooms straight to the offending hole.*

---

## Why rules *and* machine learning?

Design-for-manufacturing checks are mostly geometry. Wall thickness, draft angle
and hole spacing can be measured exactly, so that's what GeoValidate does first:
a set of deterministic rules whose thresholds live in a YAML file you can read
and change.

The machine learning sits next to the rules, not in place of them:

- An **XGBoost classifier** looks at 65 features of the part and says which kind
  of defect it most likely has. When it agrees with a rule, confidence goes up.
  When it flags something the rules didn't, you get an advisory note rather than
  a failed part.
- An **anomaly detector**, trained only on good parts, tells you when a part
  looks unlike anything it has seen. That's the safety net for problems nobody
  wrote a rule for. In testing it caught 83–100% of defect types it had never
  been shown.

Both explain themselves. The classifier shows which features pushed its
prediction (SHAP values) and the anomaly detector lists the measurements that
fell outside the normal range.

![ML details for a thin-walled bracket](docs/images/ml_details.png)

---

## Getting started

You'll need Python 3.12. It's tested on Windows 11, but every dependency also
installs on Linux and macOS.

```bash
git clone https://github.com/aipstotra-ui/GeoValidation.git
cd GeoValidation
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The trained models are already in `models/`, and `samples/` has a handful of good
and broken parts to try, so you can start right away.

### From the command line

```bash
python -m geovalidate samples/bracket_thin_wall.step
```

```
bracket_thin_wall.step  [Injection Molding]  ->  PASS WITH WARNINGS
  Critical 0 · Major 1 · Minor 0 · Info 0   anomaly 1.00
  ISS-01 Major    Thin wall                    faces [4,7]  conf 1.00
      Wall is 1.09 mm at face 4, below the 1.5 mm minimum for Injection Molding. Affected: faces 4, 7. The ML classifier agrees (100% thin wall).
  note: The anomaly detector rates this part as unusual compared with known-good parts: review recommended.
```

A few more things you can do:

```bash
python -m geovalidate part.stl --profile cnc_machining      # different process, different limits
python -m geovalidate part.step --json result.json --html report.html
python -m geovalidate part.step --no-ml                     # rules only
```

The exit code is `0` for a pass (with or without warnings), `1` for a fail and
`2` if the file couldn't be read, so you can drop it into a CI pipeline as a gate.

### In the browser

```bash
streamlit run app/streamlit_app.py
```

Upload one or more files, or generate a sample part with a defect of your choice
if you just want to see what happens. Pick a manufacturing profile and you'll get
the verdict, an interactive 3D view and the list of issues.

The 3D view can colour the part by issue severity, by wall thickness or by draft
angle. The thickness and draft scales are anchored to the limit of the profile
you picked, so red always means "below the limit":

| Wall thickness | Draft angle |
|---|---|
| ![Thin wall on an L-bracket in red](docs/images/thickness.png) | ![Box walls with no draft, from an STL](docs/images/draft.png) |
| The bracket's upright is 1.09 mm thick against a 1.5 mm minimum. | A box exported as STL with perfectly vertical walls. |

Each issue can be **accepted**, **dismissed** or commented on. Dismissing an
issue recomputes the verdict, and everything is saved, so the **Dashboard** keeps
a running history of what's been checked:

![Dashboard](docs/images/dashboard.png)

The **Models** page shows how the models did on held-out data, and the **Rules**
page lets you try different thresholds for the current session without touching
the config file:

| Models | Rules |
|---|---|
| ![Model metrics and confusion matrix](docs/images/models.png) | ![Rule thresholds editor](docs/images/rules.png) |

### Reports

Every validation can be exported as JSON (for other tools) or as a stand-alone
HTML report. The report embeds the 3D viewer, so it works offline and can be
emailed or attached to a ticket.

<p align="center"><img src="docs/images/report.png" alt="HTML report" width="720"></p>

---

## The rules

Everything here is configured in [`configs/rules.yaml`](configs/rules.yaml).
Each manufacturing profile only lists what it changes and inherits the rest.

| Rule | What it checks | Severity | Injection molding | CNC machining | 3D printing |
|---|---|---|---|---|---|
| TOPO-001 | The shell is closed (watertight) | Critical | ✓ | ✓ | ✓ |
| TOPO-002 | No non-manifold edges | Critical | ✓ | ✓ | ✓ |
| TOPO-004 | No sliver faces (< 0.01 mm²) | Minor | ✓ | ✓ | ✓ |
| TOPO-005 | Face normals point the same way | Major | ✓ | ✓ | ✓ |
| TOPO-006 | No tiny edges (< 0.01 mm) | Minor | ✓ | ✓ | ✓ |
| DFM-101 | Minimum wall thickness | Major | 1.5 mm | 0.8 mm | 0.8 mm |
| DFM-102 | Minimum draft angle (pull along +Z) | Major | 1.0° | off | off |
| DFM-103 | Hole centre to edge, as a multiple of the diameter | Major | 2.0× | 2.0× | off |
| DFM-104 | Internal corner radius | Minor | 0.5 mm | 1.0 mm | 0.5 mm |
| DFM-105 | Hole depth to diameter | Minor | ≤ 10 | ≤ 10 | ≤ 10 |

How the verdict is decided:

- any open **Critical** issue fails the part;
- any open **Major** issue gives PASS WITH WARNINGS (set `verdict.major_fails: true`
  if you'd rather fail);
- anything else passes.

ML findings on their own never fail a part. They show up as Info issues, and
they're suppressed for rules the profile switches off (no "missing draft"
nagging on a CNC part).

---

## How it works under the hood

```
file ─► ingest ─► analyze ─┬─► rules ─────────────────────┐
        heal,     faces,   │                              ├─► fusion ─► issues + verdict ─► JSON / HTML / UI
        mesh      holes,   └─► features ─► classifier ────┤
                  thickness,               anomaly ───────┘
                  draft, fillets
```

- **Ingest** (`geovalidate/ingest.py`). STEP and IGES go through OpenCascade,
  with shape healing that's logged in the result. STL and OBJ go through trimesh
  and get their duplicate vertices welded (normals are left alone, so a flipped
  mesh still gets reported). B-Rep parts are tessellated
  so that every triangle knows which CAD face it came from.
- **Analyze** (`geovalidate/analyze.py`). This is where the measuring happens:
  - surface types, including recognising cylinders and cones hiding inside
    B-spline faces;
  - wall thickness by ray casting with Embree;
  - draft angle per face;
  - holes, as coaxial concave cylinders and cones;
  - fillets and their radii.
- **Rules** (`geovalidate/rules.py`). Each rule returns pass, fail or disabled,
  with the faces involved, the measured value and a location.
- **Features and ML** (`features.py`, `ml.py`). 65 features per part: size, shape
  ratios, topology counts, surface-type mix, thickness and draft distributions,
  hole and corner statistics. They feed the classifier and the anomaly detector.
- **Fusion** (`fusion.py`). This merges rule and ML results into one ranked list
  of issues, each with confidence, priority, explanation and suggested fix.

### STL files are harder, and that's handled

A STEP file knows that a hole is a cylinder. An STL file only has triangles. To
get honest measurements from meshes, GeoValidate rebuilds the structure:

- triangles are grouped into face regions;
- cylinders and cones are fitted, and a fit is only accepted if its normals
  agree with the facets;
- draft is measured on the fitted surfaces rather than on individual facets,
  which would otherwise give lots of false "no draft" findings;
- holes are pieced back together from fragments;
- fillet radii are estimated from the creases between facets.

Mesh measurements carry a stated tolerance: ±0.3° on draft for surfaces that
couldn't be fitted, and ±15% on radius. A mesh is only flagged when it's clearly
past the limit.

---

## Training data and results

There's no public dataset of CAD parts labelled with manufacturing defects, so
the models are trained on synthetic ones. The generator builds plates,
L-brackets and boxes with holes, pockets, ribs, bosses, fillets and draft.
Building the dataset then goes like this:

1. Each generated part has to pass every rule.
2. One defect is injected into a copy of it. The defect has to be confirmed by
   its own rule, and must measure at least 10% beyond the limit, so the labels
   don't hinge on rounding.
3. Every part is saved to STEP and read back, which is exactly what happens to
   an upload.
4. Every part is also saved as a bare mesh, so the models learn both file types.

```bash
python training/build_dataset.py --n 3000 --workers 8   # about 6 minutes with 15 workers
python training/train_models.py                         # a few seconds
```

The train, validation and test splits are made per source part. A part, its
defective twin and their mesh versions always land in the same split, so the
test set is genuinely unseen.

On the full dataset (3,000 parts → 6,000 records) the rules flagged **0 of
3,000** good parts and caught **all 3,000** injected defects, for both STEP and
STL. On the 900-record test split:

| | STEP (B-Rep) | STL (mesh) | Overall |
|---|---|---|---|
| Classifier accuracy | 1.000 | 0.973 | 0.987 |
| Anomaly detector ROC-AUC | 0.997 | 0.977 | 0.990 |
| Good parts the anomaly detector flags | 1.3% | 3.6% | 2.4% |

To see whether the anomaly detector really covers unknown problems, we retrained
the classifier with one defect type removed and tested on that type:

| Defect the classifier never saw | Classifier flags it | Anomaly detector flags it |
|---|---|---|
| Thin wall | 1% | 100% |
| Missing draft | 3% | 100% |
| Hole near edge | 7% | 100% |
| Sharp internal corner | 12% | 83% |
| Open shell | 0% | 100% |

The full numbers are in [`models/metrics.json`](models/metrics.json) and on the
Models page.

A fair caveat: the rules look perfect here partly because the labels come from
the same measurements. The interesting part is the ML. It ranks and explains,
it gives a second opinion, and it catches what no rule describes.

---

## Tests

```bash
pytest
```

There are 56 tests and they take about a minute. They cover:

- the rules on hand-built shapes with known answers;
- a fixed-seed regression benchmark: every part family must pass as STEP and as
  STL, and every defect must be caught in every family both ways;
- mesh repair (welding, open and inverted meshes);
- the fusion and verdict logic;
- full end-to-end runs through the pipeline and the CLI.

---

## Project layout

```
geovalidate/        the library: ingest, analyze, rules, features, ml, fusion, pipeline, report, viz
app/                Streamlit UI
configs/rules.yaml  rules and manufacturing profiles
training/           part generator, defect injection, dataset builder, model training
models/             trained models and their metrics
samples/            example STEP/STL parts (python samples/make_samples.py rebuilds them)
tests/              pytest suite
docs/images/        screenshots for this README
```

`data/` (the training set) and `results/` (saved validations) are created
locally and aren't checked in.

## Limitations

- **The models have only seen synthetic parts**: three families from one
  generator. On your own parts the anomaly detector will often say "review
  recommended" simply because they look unfamiliar. Treat the ML output as
  advice until it's retrained on real, reviewed parts. The rules don't depend
  on training data at all.
- **STL measurements are approximate**: ±0.3° draft on unfitted surfaces, ±15%
  on radius. A very coarse export can hide small fillets entirely.
- **Draft assumes one pull direction** (+Z by default, configurable per
  profile). Parting lines and side actions aren't modelled.
- **It's a prototype**: five defect types and single-body parts. Assemblies,
  tolerances and sheet-metal rules are out of scope for now.
