"""GeoValidate web UI (Streamlit).

Run from the project root::

    streamlit run app/streamlit_app.py

Pages
-----
* Validate   - upload STEP / IGES / STL / OBJ files (one or a batch) or
               generate a synthetic sample part, pick a manufacturing
               profile, validate, inspect issues in the 3D viewer, accept /
               dismiss / comment on issues, download JSON and HTML reports.
* Dashboard  - every saved validation result, verdict and issue statistics.
* Models     - metrics of the trained classifier and anomaly detector.
* Rules      - rule thresholds per profile, with session-only overrides.
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from geovalidate import DEFECT_TYPES, __version__  # noqa: E402
from geovalidate.config import (  # noqa: E402
    MODELS_DIR,
    SEVERITIES,
    load_config,
    profile_label,
    profile_names,
    resolve_profile,
)
from geovalidate.ml import models_available  # noqa: E402
from geovalidate.pipeline import load_results, recompute, save_result, validate_file  # noqa: E402
from geovalidate.report import to_html, to_json  # noqa: E402
from geovalidate.rules import RULES  # noqa: E402
from geovalidate.viz import SEVERITY_COLORS, make_figure  # noqa: E402

SUPPORTED = ["step", "stp", "iges", "igs", "stl", "obj"]
VERDICT_STYLE = {
    "PASS": ("#1a7f37", "#e6f4ea"),
    "PASS WITH WARNINGS": ("#9a6700", "#fff8e1"),
    "FAIL": ("#b42318", "#fdecea"),
}
DEFECT_LABELS = {
    "thin_wall": "Thin wall",
    "missing_draft": "Missing draft",
    "hole_near_edge": "Hole near edge",
    "sharp_internal_corner": "Sharp internal corner",
    "open_shell": "Open shell",
}

st.set_page_config(page_title="GeoValidate", page_icon=":material/deployed_code:", layout="wide")


# --------------------------------------------------------------------------- state


def _state():
    ss = st.session_state
    ss.setdefault("runs", [])          # list of {"result": dict, "analysis": Analysis}
    ss.setdefault("selected", 0)
    ss.setdefault("overrides", {})     # {profile: {rule_id: {key: value}}}
    return ss


def effective_config() -> dict:
    """Rules config with this session's threshold overrides applied."""
    cfg = copy.deepcopy(load_config())
    for prof, rules in _state()["overrides"].items():
        if prof not in cfg["profiles"]:
            continue
        pr = cfg["profiles"][prof].setdefault("rules", {}) or {}
        cfg["profiles"][prof]["rules"] = pr
        for rid, vals in rules.items():
            pr.setdefault(rid, {}).update(vals)
    return cfg


# --------------------------------------------------------------------------- helpers


def verdict_banner(result: dict):
    fg, bg = VERDICT_STYLE.get(result["verdict"], ("#333", "#eee"))
    c = result["counts"]
    st.markdown(
        f"""<div style="border-left:6px solid {fg};background:{bg};padding:14px 18px;border-radius:6px;margin-bottom:8px">
        <div style="font-size:1.6rem;font-weight:700;color:{fg}">{result['verdict']}</div>
        <div style="color:#333">{result['file']} &middot; {result['profile_label']} &middot; {result['input_type']}
        &middot; Critical {c['Critical']} &middot; Major {c['Major']} &middot; Minor {c['Minor']} &middot; Info {c['Info']}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def run_validation(path: str, name: str, profile: str, use_ml: bool) -> dict:
    run = validate_file(path, profile=profile, config=effective_config(), use_ml=use_ml, name=name)
    save_result(run.result)
    return {"result": run.result, "analysis": run.analysis}


@st.cache_data(show_spinner=False, max_entries=64)
def generate_sample(family: str, defect: str, seed: int, as_mesh: bool) -> tuple[bytes, str, str]:
    """Build a synthetic part (optionally with a verified defect) as file bytes."""
    from geovalidate.ingest import export_step
    from training.generate_parts import generate_good_part
    from training.inject_defects import inject_verified

    rng = np.random.default_rng(seed)
    params, shape, geom, _a, _r = generate_good_part(family, rng)
    info = "valid part"
    if defect != "none":
        _p, shape, geom, _a, _r, inj = inject_verified(defect, params, shape, rng)
        info = f"{DEFECT_LABELS[defect]} injected ({inj.get('method')})"
    suffix = ".stl" if as_mesh else ".step"
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sample" + suffix)
        if as_mesh:
            geom.mesh.export(path)
        else:
            export_step(shape, path)
        with open(path, "rb") as fh:
            data = fh.read()
    name = f"{family}_{defect}_s{seed}{suffix}"
    return data, name, info


def validate_bytes(data: bytes, name: str, profile: str, use_ml: bool) -> dict:
    suffix = os.path.splitext(name)[1].lower() or ".step"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return run_validation(path, name, profile, use_ml)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def batch_table(runs: list) -> pd.DataFrame:
    rows = []
    for r in runs:
        res = r["result"]
        rows.append({
            "file": res["file"],
            "verdict": res["verdict"],
            "critical": res["counts"]["Critical"],
            "major": res["counts"]["Major"],
            "minor": res["counts"]["Minor"],
            "anomaly": res["anomaly_score"],
            "ml prediction": (res["classifier"] or {}).get("predicted"),
            "profile": res["profile_label"],
            "time (s)": res["processing_time_s"],
            "job id": res["job_id"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- pages


def page_validate():
    ss = _state()
    cfg = effective_config()
    st.title("Validate a part")

    with st.container(border=True):
        left, right = st.columns([3, 2])
        with left:
            source = st.segmented_control("Input", ["Upload files", "Generate a sample part"],
                                          default="Upload files", required=True)
        with right:
            names = profile_names(cfg)
            profile = st.selectbox("Manufacturing profile", names, index=names.index(cfg["default_profile"]),
                                   format_func=lambda n: profile_label(cfg, n))
            use_ml = st.toggle("Use ML models", value=models_available(),
                               disabled=not models_available(),
                               help="Classifier + anomaly detector. Train them with training/train_models.py.")

        if source == "Upload files":
            files = st.file_uploader("STEP, IGES, STL or OBJ (several files = batch)", type=SUPPORTED,
                                     accept_multiple_files=True)
            if st.button("Validate", type="primary", disabled=not files):
                new = []
                bar = st.progress(0.0, text="Validating ...")
                for k, f in enumerate(files):
                    try:
                        new.append(validate_bytes(f.getvalue(), f.name, profile, use_ml))
                    except Exception as exc:  # show the error, keep the batch going
                        st.error(f"{f.name}: could not be validated: {exc}")
                    bar.progress((k + 1) / len(files), text=f"Validated {k + 1} of {len(files)}")
                bar.empty()
                if new:
                    ss["runs"] = new
                    ss["selected"] = 0
        else:
            c1, c2, c3, c4 = st.columns(4)
            family = c1.selectbox("Part family", ["plate", "l_bracket", "box"],
                                  format_func=lambda f: {"plate": "Plate", "l_bracket": "L-bracket", "box": "Box"}[f])
            defect = c2.selectbox("Defect", ["none"] + DEFECT_TYPES,
                                  format_func=lambda d: "None (valid part)" if d == "none" else DEFECT_LABELS[d])
            seed = c3.number_input("Seed", min_value=0, max_value=10**6, value=7, step=1)
            fmt = c4.selectbox("Export as", ["STEP (B-Rep)", "STL (mesh)"])
            if st.button("Generate and validate", type="primary"):
                with st.spinner("Building the part ..."):
                    try:
                        data, name, info = generate_sample(family, defect, int(seed), fmt.startswith("STL"))
                    except Exception as exc:
                        st.error(f"Could not generate this part ({exc}). Try another seed.")
                        data = None
                if data is not None:
                    with st.spinner("Validating ..."):
                        run = validate_bytes(data, name, profile, use_ml)
                    run["sample_info"] = info
                    run["sample_bytes"] = data
                    ss["runs"] = [run]
                    ss["selected"] = 0

    runs = ss["runs"]
    if not runs:
        st.info("Upload a CAD file or generate a sample part to start.")
        return

    if len(runs) > 1:
        st.subheader(f"Batch: {len(runs)} files")
        df = batch_table(runs)
        st.dataframe(df, hide_index=True)
        st.download_button("Download batch summary (CSV)", df.to_csv(index=False).encode(), "batch_summary.csv",
                           "text/csv")
        ss["selected"] = st.selectbox("Show details for", range(len(runs)), index=min(ss["selected"], len(runs) - 1),
                                      format_func=lambda i: runs[i]["result"]["file"])
    show_run(runs[ss["selected"]])


def show_run(run: dict):
    result, analysis = run["result"], run["analysis"]
    verdict_banner(result)
    if run.get("sample_info"):
        st.caption(f"Generated sample: {run['sample_info']}")
        st.download_button("Download the sample file", run["sample_bytes"], result["file"])

    m1, m2, m3, m4 = st.columns([1, 1, 1.7, 1])
    m1.metric("Open issues", sum(1 for i in result["issues"] if i.get("status") != "dismissed"))
    m2.metric("Anomaly score", "n/a" if result["anomaly_score"] is None else f"{result['anomaly_score']:.2f}",
              help="0-1; above 0.5 the part is unusual compared with known-good parts.")
    pred = (result["classifier"] or {}).get("predicted")
    if pred:
        prob = result["classifier"]["probabilities"][pred]
        m3.metric(f"ML classifier ({prob:.0%})", DEFECT_LABELS.get(pred, pred.capitalize()),
                  help="Most likely class from the XGBoost part classifier, with its probability.")
    else:
        m3.metric("ML classifier", "n/a")
    m4.metric("Processing time", f"{result['processing_time_s']:.1f} s")
    for note in result["notes"]:
        if "review" in note.lower():
            st.warning(note)
        else:
            st.caption(note)

    view_col, issue_col = st.columns([3, 2], gap="large")
    issues = result["issues"]
    with issue_col:
        st.subheader("Issues")
        focus = issue_list(result)
    with view_col:
        mode = st.segmented_control("Colour by", ["severity", "thickness", "draft"], default="severity",
                                    required=True, format_func=str.capitalize, key=f"mode_{result['job_id']}")
        hl = None
        if focus is not None:
            hl = issues[focus]["faces"]
            st.caption(f"Focused on {issues[focus]['issue_id']}: {issues[focus]['title']} (faces {hl[:12]}"
                       f"{' ...' if len(hl) > 12 else ''})")
        thr = {r["rule_id"]: r["threshold"] for r in result["rules"]}
        fig = make_figure(analysis, [i for i in issues if i.get("status") != "dismissed"], mode=mode,
                          highlight_faces=hl, height=560,
                          limits={"thickness": thr.get("DFM-101"), "draft": thr.get("DFM-102")})
        st.plotly_chart(fig, key=f"fig_{result['job_id']}_{mode}_{focus}")
        legend = " ".join(
            f"<span style='display:inline-block;width:12px;height:12px;background:{c};border-radius:2px;"
            f"margin:0 4px 0 12px'></span>{s}" for s, c in SEVERITY_COLORS.items())
        if mode == "severity":
            st.markdown(f"<div style='font-size:0.85rem'>{legend}</div>", unsafe_allow_html=True)

    tabs = st.tabs(["ML details", "Rules", "Geometry", "Downloads"])
    with tabs[0]:
        ml_details(result)
    with tabs[1]:
        rdf = pd.DataFrame(result["rules"])
        st.dataframe(rdf, hide_index=True)
    with tabs[2]:
        g = result["geometry_summary"]
        st.json(g, expanded=True)
        if result["healing_log"]:
            st.write("Healing log")
            st.json(result["healing_log"])
    with tabs[3]:
        base = os.path.splitext(result["file"])[0]
        st.download_button("JSON report", to_json(result).encode("utf-8"), f"{base}_geovalidate.json",
                           "application/json")
        st.download_button("HTML report", to_html(result, analysis).encode("utf-8"), f"{base}_geovalidate.html",
                           "text/html")


def issue_list(result: dict):
    """Issue cards with review actions; returns the index of the focused issue."""
    issues = result["issues"]
    if not issues:
        st.success("No issues found.")
        return None
    key = f"focus_{result['job_id']}"
    focus = st.session_state.get(key)
    for k, iss in enumerate(issues):
        color = SEVERITY_COLORS.get(iss["severity"], "#888")
        status = iss.get("status", "open")
        title = f"{iss['issue_id']} · {iss['severity']} · {iss['title']}"
        if status != "open":
            title += f"  [{status}]"
        with st.expander(title, expanded=(k == focus)):
            st.markdown(f"<div style='border-left:4px solid {color};padding-left:8px'>{iss['explanation']}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"**Fix:** {iss['suggested_fix']}")
            meta = [f"source `{iss['source']}`", f"confidence {iss['confidence']:.2f}"]
            if iss.get("measured_value") is not None:
                meta.append(f"measured {iss['measured_value']} {iss.get('unit') or ''} (limit {iss.get('threshold')})")
            if iss.get("ml_probability") is not None:
                meta.append(f"ML probability {iss['ml_probability']:.2f}")
            st.caption(" · ".join(meta))
            b1, b2, b3 = st.columns(3)
            if b1.button("Show in 3D", key=f"f_{result['job_id']}_{k}", disabled=not iss["faces"]):
                st.session_state[key] = None if focus == k else k
                st.rerun()
            if status != "accepted" and b2.button("Accept", key=f"a_{result['job_id']}_{k}"):
                set_status(result, k, "accepted")
            if status != "dismissed" and b3.button("Dismiss", key=f"d_{result['job_id']}_{k}"):
                set_status(result, k, "dismissed")
            if status != "open" and b3.button("Reopen", key=f"o_{result['job_id']}_{k}"):
                set_status(result, k, "open")
            comment = st.text_input("Comment", value=iss.get("comment", ""), key=f"c_{result['job_id']}_{k}")
            if comment != iss.get("comment", ""):
                iss["comment"] = comment
                save_result(result)
    if focus is not None and focus < len(issues):
        if st.button("Clear 3D focus"):
            st.session_state[key] = None
            st.rerun()
        return focus
    return None


def set_status(result: dict, k: int, status: str):
    result["issues"][k]["status"] = status
    recompute(result)
    save_result(result)
    st.rerun()


def ml_details(result: dict):
    ml = result.get("ml")
    if not ml:
        st.info("No ML output for this run (models not trained or ML turned off).")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Classifier probabilities**")
        probs = ml["classifier"]["probabilities"]
        labels = [DEFECT_LABELS.get(k, k.capitalize()) for k in probs]
        fig = go.Figure(go.Bar(x=list(probs.values()), y=labels, orientation="h",
                               marker_color=["#1a7f37" if k == "valid" else "#d62728" for k in probs]))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 1], tickformat=".0%"))
        st.plotly_chart(fig, key=f"probs_{result['job_id']}")
        st.markdown("**Why (top SHAP contributions to the predicted class)**")
        st.dataframe(pd.DataFrame(ml["classifier"]["top_features"]), hide_index=True)
    with c2:
        an = ml["anomaly"]
        st.markdown("**Anomaly detector**")
        st.write(f"Score {an['score']:.3f} (threshold {an['threshold']}) using the "
                 f"{'mesh' if an.get('detector') == 'mesh' else 'B-Rep'} detector.")
        if an["top_deviations"]:
            st.markdown("Features outside the range seen on good parts:")
            st.dataframe(pd.DataFrame([{
                "feature": d["feature"], "value": round(d["value"], 4),
                "normal range": f"{d['normal_range'][0]:.3g} to {d['normal_range'][1]:.3g}",
            } for d in an["top_deviations"]]), hide_index=True)
        else:
            st.write("Every feature is within the range seen on good parts.")


def page_dashboard():
    st.title("Dashboard")
    results = load_results()
    if not results:
        st.info("No saved validations yet. Results are stored in the results/ folder.")
        return
    df = pd.DataFrame([{
        "time": r["timestamp"], "file": r["file"], "profile": r.get("profile_label"), "verdict": r["verdict"],
        "critical": r["counts"]["Critical"], "major": r["counts"]["Major"], "minor": r["counts"]["Minor"],
        "anomaly": r.get("anomaly_score"), "input": r.get("input_type"), "job id": r["job_id"],
    } for r in results])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validations", len(df))
    c2.metric("Pass", int((df.verdict == "PASS").sum()))
    c3.metric("Pass with warnings", int((df.verdict == "PASS WITH WARNINGS").sum()))
    c4.metric("Fail", int((df.verdict == "FAIL").sum()))
    g1, g2 = st.columns(2)
    with g1:
        vc = df.verdict.value_counts()
        fig = go.Figure(go.Bar(x=vc.index, y=vc.values,
                               marker_color=[VERDICT_STYLE.get(v, ("#888",))[0] for v in vc.index]))
        fig.update_layout(title="Verdicts", height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, key="dash_verdicts")
    with g2:
        types = {}
        for r in results:
            for i in r["issues"]:
                if i.get("status") != "dismissed" and i["severity"] != "Info":
                    types[i["title"]] = types.get(i["title"], 0) + 1
        if types:
            fig = go.Figure(go.Bar(x=list(types.values()), y=list(types.keys()), orientation="h",
                                   marker_color="#ff7f0e"))
            fig.update_layout(title="Open issues by type", height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, key="dash_types")
    st.dataframe(df, hide_index=True)
    st.download_button("Download as CSV", df.to_csv(index=False).encode(), "geovalidate_results.csv", "text/csv")


def page_models():
    st.title("Models")
    path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.isfile(path):
        st.info("No trained models. Run `python training/build_dataset.py` then `python training/train_models.py`.")
        return
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    meta_path = os.path.join(MODELS_DIR, "model_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    ds = meta.get("dataset", {})
    st.caption(f"Trained {m['trained_at']} on {ds.get('records', '?')} records "
               f"({ds.get('parts', '?')} synthetic parts as B-Rep and mesh); evaluated on the held-out test split "
               f"({m['splits']['test']} records, split by source part).")
    c = m["classifier"]
    a = m["anomaly"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Classifier accuracy", f"{c['accuracy']:.3f}")
    k2.metric("Macro F1", f"{c['macro_f1']:.3f}")
    k3.metric("Calibration error (ECE)", f"{c['calibration']['ece']:.3f}")
    k4.metric("Anomaly ROC-AUC", f"{a['roc_auc']:.3f}")

    t = st.tabs(["Per class", "Confusion matrix", "By input type", "Ablation", "Held-out defects", "Features"])
    with t[0]:
        st.dataframe(pd.DataFrame(c["per_class"]).T, column_config=None)
    with t[1]:
        cm = np.array(c["confusion_matrix"]["matrix"])
        labels = [DEFECT_LABELS.get(x, x.capitalize()) for x in c["confusion_matrix"]["labels"]]
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Blues", text=cm, texttemplate="%{text}",
                                   showscale=False))
        fig.update_layout(height=460, xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, key="cm")
    with t[2]:
        if "by_input_type" in m:
            st.dataframe(pd.DataFrame(m["by_input_type"]).T)
    with t[3]:
        ab = {k: v for k, v in m["ablation_test_split"].items() if isinstance(v, dict)}
        st.dataframe(pd.DataFrame(ab).T[["precision", "recall", "f1", "tp", "fp", "fn", "tn"]])
        st.caption(m["ablation_test_split"].get("note", ""))
    with t[4]:
        st.write("The classifier is retrained without one defect type; can the system still flag those parts?")
        st.dataframe(pd.DataFrame(m["held_out_defect_types"]).T)
    with t[5]:
        st.dataframe(pd.DataFrame(c["top_features_by_gain"]), hide_index=True)
        st.markdown(f"Anomaly flag rate by class: `{a['flag_rate_by_class']}`")


def page_rules():
    ss = _state()
    st.title("Rules and profiles")
    base = load_config()
    names = profile_names(base)
    profile = st.selectbox("Profile", names, index=names.index(base["default_profile"]),
                           format_func=lambda n: profile_label(base, n))
    eff = resolve_profile(effective_config(), profile)
    rows = []
    for rid, p in eff.items():
        rule = RULES.get(rid)
        key = rule.threshold_key if rule else None
        rows.append({
            "rule": rid, "name": p.get("name", rid), "category": p.get("category"), "enabled": bool(p["enabled"]),
            "severity": p["severity"], "threshold": key or "", "value": float(p[key]) if key and key in p else None,
        })
    df = pd.DataFrame(rows)
    st.write("Edit thresholds, severities or switch rules off for **this session**. "
             "Permanent changes go in `configs/rules.yaml`.")
    edited = st.data_editor(
        df, hide_index=True, key=f"editor_{profile}",
        disabled=["rule", "name", "category", "threshold"],
        column_config={
            "severity": st.column_config.SelectboxColumn(options=SEVERITIES, required=True),
            "value": st.column_config.NumberColumn(min_value=0.0, step=0.001, format="%.3f"),
        },
    )
    c1, c2 = st.columns(2)
    if c1.button("Apply for this session", type="primary"):
        over = {}
        for _, row in edited.iterrows():
            vals = {"enabled": bool(row["enabled"]), "severity": row["severity"]}
            if row["threshold"] and row["value"] is not None and not pd.isna(row["value"]):
                vals[row["threshold"]] = float(row["value"])
            over[row["rule"]] = vals
        ss["overrides"][profile] = over
        st.success("Overrides applied. New validations in this session use them.")
    if c2.button("Reset to file defaults"):
        ss["overrides"].pop(profile, None)
        st.session_state.pop(f"editor_{profile}", None)
        st.rerun()
    if ss["overrides"]:
        st.caption(f"Profiles with session overrides: {', '.join(profile_label(base, p) for p in ss['overrides'])}")


def main():
    _state()
    with st.sidebar:
        st.markdown("## GeoValidate")
        st.caption(f"Automated CAD geometry validation · v{__version__}")
        page = st.radio("Page", ["Validate", "Dashboard", "Models", "Rules"], label_visibility="collapsed")
        st.divider()
        st.caption("Models: " + ("loaded" if models_available() else "not trained (rules only)"))
    {"Validate": page_validate, "Dashboard": page_dashboard, "Models": page_models, "Rules": page_rules}[page]()


main()
