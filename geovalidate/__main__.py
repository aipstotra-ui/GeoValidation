"""Command-line validation.

    python -m geovalidate part.step [--profile cnc_machining] [--json out.json] [--html out.html]
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config, profile_names
from .ingest import IngestError
from .pipeline import validate_file
from .report import to_html, to_json


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    cfg = load_config()
    ap = argparse.ArgumentParser(prog="python -m geovalidate", description="Validate a CAD file.")
    ap.add_argument("file", help="STEP, IGES, STL or OBJ file")
    ap.add_argument("--profile", default=cfg["default_profile"], choices=profile_names(cfg))
    ap.add_argument("--json", help="write the JSON result here")
    ap.add_argument("--html", help="write the HTML report here")
    ap.add_argument("--no-ml", action="store_true", help="rules only")
    args = ap.parse_args(argv)
    try:
        run = validate_file(args.file, profile=args.profile, config=cfg, use_ml=not args.no_ml)
    except IngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    r = run.result
    c = r["counts"]
    print(f"{r['file']}  [{r['profile_label']}]  ->  {r['verdict']}")
    print(f"  Critical {c['Critical']} · Major {c['Major']} · Minor {c['Minor']} · Info {c['Info']}"
          + (f"   anomaly {r['anomaly_score']:.2f}" if r["anomaly_score"] is not None else ""))
    for i in r["issues"]:
        faces = ",".join(map(str, i["faces"][:6])) + ("…" if len(i["faces"]) > 6 else "")
        print(f"  {i['issue_id']} {i['severity']:8s} {i['title']:28s} faces [{faces}]  conf {i['confidence']:.2f}")
        print(f"      {i['explanation']}")
    for n in r["notes"]:
        print(f"  note: {n}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(to_json(r))
    if args.html:
        with open(args.html, "w", encoding="utf-8") as fh:
            fh.write(to_html(r, run.analysis))
    return 1 if r["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
