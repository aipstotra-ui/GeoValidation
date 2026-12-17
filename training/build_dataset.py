"""Modules 8-10: build the synthetic dataset.

For every pair index ``i`` this script

1. generates a valid part (family rotates plate / l_bracket / box) and checks
   it against every rule of the default profile,
2. injects one defect (type rotates through the five prototype defects) and
   confirms it with the rule that measures that defect,
3. writes both parts to STEP and reads them back - exactly what the
   validator sees for an uploaded file (e.g. STEP stores some tori as
   surfaces of revolution) - then auto-labels them and extracts features,
4. also records each part as a bare triangle mesh (what an STL export of it
   contains) with the same label, so the models learn both input types.

The good part, its defective copy and their mesh versions share a ``group``
id, and the train / validation / test split is done by group, so related
records never land in different splits.

Usage::

    python training/build_dataset.py --n 3000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from geovalidate import DEFECT_TYPES  # noqa: E402
from geovalidate.config import DATA_DIR, load_config, resolve_profile  # noqa: E402
from geovalidate.features import FEATURE_NAMES, extract_features  # noqa: E402

DATASET_VERSION = "1.2.0"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def _record(part_id, family, group, params, analysis, results, defect_info, source_part, severity_of):
    failed = [r["rule_id"] for r in results if r["status"] == "fail"]
    input_type = analysis.geometry.source
    defects = []
    if defect_info is not None:
        defects.append({
            "type": defect_info["type"],
            "faces": defect_info.get("faces", []),
            "severity": severity_of(defect_info["type"]),
            "method": defect_info.get("method"),
            "param": defect_info.get("param", {}),
            "measured": defect_info.get("measured"),
        })
    return {
        "part_id": part_id if input_type == "brep" else part_id + "_mesh",
        "input_type": input_type,
        "family": family,
        "group": group,
        "is_defective": defect_info is not None,
        "label": defect_info["type"] if defect_info is not None else "valid",
        "defects": defects,
        "source_part": source_part,
        "failed_rules": failed,
        "params": _jsonable(params),
        "features": extract_features(analysis),
    }


def make_pair(i: int, seed: int, save_dir: str | None = None, with_mesh: bool = True) -> dict:
    """Generate the good part ``i`` and its defective copy (runs in a worker)."""
    from geovalidate.analyze import analyze
    from geovalidate.ingest import export_step, from_mesh, load_file
    from geovalidate.rules import run_rules
    from training.generate_parts import FAMILIES, GenerationError, generate_good_part
    from training.inject_defects import DEFECT_RULE, inject_verified

    cfg = load_config()
    prof = resolve_profile(cfg)

    def severity_of(defect):
        return prof[DEFECT_RULE[defect]]["severity"]

    def add(records, part_id, family, params, shape, info, source):
        # STEP round trip: the features the validator computes for an uploaded file
        fd, path = tempfile.mkstemp(suffix=".step")
        os.close(fd)
        try:
            export_step(shape, path)
            geom = load_file(path, name=part_id)
        finally:
            os.remove(path)
        ana = analyze(geom)
        results = run_rules(ana, None, cfg)
        records.append(_record(part_id, family, i, params, ana, results, info, source, severity_of))
        if with_mesh:
            mgeom = from_mesh(geom.mesh.copy(), name=part_id)
            mana = analyze(mgeom)
            mres = run_rules(mana, None, cfg)
            records.append(_record(part_id, family, i, params, mana, mres, info, source, severity_of))

    rng = np.random.default_rng([seed, i])
    family = FAMILIES[i % len(FAMILIES)]
    defect = DEFECT_TYPES[(i // len(FAMILIES)) % len(DEFECT_TYPES)]
    out = {"index": i, "records": [], "errors": []}
    try:
        params, shape, geom, ana, results = generate_good_part(family, rng)
    except GenerationError as exc:
        out["errors"].append(f"good {family}: {exc}")
        return out
    good_id = f"{family}_{i:06d}"
    add(out["records"], good_id, family, params, shape, None, None)
    if save_dir:
        from geovalidate.ingest import export_step

        export_step(shape, os.path.join(save_dir, good_id + ".step"))

    # defective copy: derived from the good part; if this part cannot host the
    # defect (e.g. a thin plate has no room for a pocket), use a fresh base part
    # of the same family (same group, so it stays in the same split)
    base_params, base_shape, source = params, shape, good_id
    for attempt in range(4):
        try:
            dparams, dshape, _dg, _da, _dr, info = inject_verified(defect, base_params, base_shape, rng)
            did = f"{family}_{i:06d}_def"
            add(out["records"], did, family, dparams, dshape, info, source)
            if save_dir:
                from geovalidate.ingest import export_step

                export_step(dshape, os.path.join(save_dir, did + ".step"))
            break
        except GenerationError as exc:
            out["errors"].append(f"inject {defect} into {family} (attempt {attempt + 1}): {exc}")
            try:
                base_params, base_shape, _g, _a, _r = generate_good_part(family, rng)
                source = None
            except GenerationError as exc2:
                out["errors"].append(f"rebase {family}: {exc2}")
                break
    return out


def _safe_make_pair(args):
    i, seed, save_dir, with_mesh = args
    try:
        return make_pair(i, seed, save_dir, with_mesh)
    except Exception:  # never lose the whole run to one part
        return {"index": i, "records": [], "errors": [traceback.format_exc(limit=3)]}


def assign_splits(groups: list[int], seed: int) -> dict:
    rng = np.random.default_rng(seed + 7919)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = int(round(SPLIT_FRACTIONS[0] * n))
    n_val = int(round(SPLIT_FRACTIONS[1] * n))
    split = {}
    for k, g in enumerate(uniq):
        split[int(g)] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
    return split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000, help="total number of parts (half good, half defective)")
    ap.add_argument("--no-mesh", action="store_true", help="do not add the bare-mesh version of every part")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--save-parts", action="store_true", help="also write every part as a STEP file")
    args = ap.parse_args(argv)

    n_pairs = max(1, args.n // 2)
    os.makedirs(args.out, exist_ok=True)
    save_dir = None
    if args.save_parts:
        save_dir = os.path.join(args.out, "parts")
        os.makedirs(save_dir, exist_ok=True)

    t0 = time.time()
    print(f"Building {n_pairs} good/defective pairs with {args.workers} workers ...", flush=True)
    results = []
    errors = []
    jobs = [(i, args.seed, save_dir, not args.no_mesh) for i in range(n_pairs)]
    if args.workers <= 1:
        iterator = (_safe_make_pair(j) for j in jobs)
        for k, res in enumerate(iterator, 1):
            results.append(res)
            if k % 50 == 0 or k == n_pairs:
                print(f"  {k}/{n_pairs} pairs  ({time.time() - t0:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_safe_make_pair, j) for j in jobs]
            for k, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if k % 50 == 0 or k == n_pairs:
                    print(f"  {k}/{n_pairs} pairs  ({time.time() - t0:.0f}s)", flush=True)
    results.sort(key=lambda r: r["index"])
    records = [rec for r in results for rec in r["records"]]
    for r in results:
        errors += [f"[{r['index']}] {e}" for e in r["errors"]]

    split = assign_splits([rec["group"] for rec in records], args.seed)
    for rec in records:
        rec["split"] = split[rec["group"]]

    labels_path = os.path.join(args.out, "labels.jsonl")
    with open(labels_path, "w", encoding="utf-8") as fh:
        for rec in records:
            lab = {k: v for k, v in rec.items() if k != "features"}
            fh.write(json.dumps(lab) + "\n")

    features_path = os.path.join(args.out, "features.csv")
    cols = ["part_id", "group", "split", "input_type", "family", "label", "is_defective", "failed_rules"] + FEATURE_NAMES
    with open(features_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for rec in records:
            row = [rec["part_id"], rec["group"], rec["split"], rec["input_type"], rec["family"], rec["label"],
                   int(rec["is_defective"]), ";".join(rec["failed_rules"])]
            row += [repr(float(rec["features"][n])) for n in FEATURE_NAMES]
            w.writerow(row)

    counts = {}
    for rec in records:
        counts[rec["label"]] = counts.get(rec["label"], 0) + 1
    summary = {
        "dataset_version": DATASET_VERSION,
        "seed": args.seed,
        "requested_parts": args.n,
        "parts": sum(1 for r in records if r["input_type"] == "brep"),
        "records": len(records),
        "good": sum(1 for r in records if not r["is_defective"]),
        "defective": sum(1 for r in records if r["is_defective"]),
        "by_label": counts,
        "by_input_type": {t: sum(1 for r in records if r["input_type"] == t) for t in ("brep", "mesh")},
        "by_split": {s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "test")},
        "derived_from_good_part": sum(1 for r in records if r["is_defective"] and r["source_part"]),
        "errors": len(errors),
        "seconds": round(time.time() - t0, 1),
        "feature_names": FEATURE_NAMES,
    }
    with open(os.path.join(args.out, "dataset_info.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(args.out, "errors.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(errors))
    print(json.dumps({k: v for k, v in summary.items() if k != "feature_names"}, indent=2))
    print(f"Wrote {labels_path} and {features_path}")


if __name__ == "__main__":
    main()
