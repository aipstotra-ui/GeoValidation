"""Module 7: Report generator (JSON + self-contained HTML)."""

from __future__ import annotations

import json

import numpy as np
from jinja2 import Environment, select_autoescape

from .viz import SEVERITY_COLORS


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_json(result: dict, indent: int = 2) -> str:
    return json.dumps(result, indent=indent, default=_default, ensure_ascii=False)


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GeoValidate report - {{ r.file }}</title>
<style>
  body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; color: #1f2328; background: #f6f7f9; }
  .wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 17px; margin: 28px 0 10px; }
  .muted { color: #59636e; font-size: 13px; }
  .banner { border-radius: 10px; padding: 16px 20px; color: #fff; margin: 18px 0; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .banner .v { font-size: 24px; font-weight: 700; letter-spacing: .5px; }
  .FAIL { background: #c62828; } .PASS { background: #2e7d32; } .WARN { background: #ef6c00; }
  .chips span { display: inline-block; background: rgba(255,255,255,.18); border-radius: 12px; padding: 3px 10px; margin-left: 6px; font-size: 13px; }
  table { border-collapse: collapse; width: 100%; background: #fff; border-radius: 8px; overflow: hidden; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #eaecef; vertical-align: top; }
  th { background: #f0f2f5; font-weight: 600; }
  .sev { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }
  .card { background: #fff; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; border-left: 5px solid #ccc; }
  .card h3 { margin: 0 0 6px; font-size: 15px; }
  .kv { display: grid; grid-template-columns: 170px 1fr; gap: 4px 12px; font-size: 13px; }
  .kv div:nth-child(odd) { color: #59636e; }
  .fix { background: #f3f8f3; border-radius: 6px; padding: 8px 10px; margin-top: 8px; font-size: 13px; }
  .viewer { background: #fff; border-radius: 8px; padding: 6px; }
  .dismissed { opacity: .55; }
  code { font-size: 12px; }
</style>
</head>
<body><div class="wrap">
<h1>GeoValidate report</h1>
<div class="muted">{{ r.file }} &middot; profile <b>{{ r.profile_label }}</b> &middot; {{ r.timestamp }} &middot; job {{ r.job_id }}</div>

<div class="banner {{ banner_class }}">
  <div class="v">{{ r.verdict }}</div>
  <div class="chips">
    {% for s in ['Critical','Major','Minor','Info'] %}<span>{{ s }} {{ r.counts[s] }}</span>{% endfor %}
    {% if r.anomaly_score is not none %}<span>Anomaly {{ '%.2f'|format(r.anomaly_score) }}{% if r.review_recommended %} &middot; review recommended{% endif %}</span>{% endif %}
  </div>
</div>

{% if figure_html %}<h2>3D view</h2><div class="viewer">{{ figure_html|safe }}</div>
<div class="muted">Red = Critical, orange = Major, yellow = Minor, blue = Info, gray = no issues.</div>{% endif %}

<h2>Summary by category</h2>
<table><tr><th>Category</th><th>Critical</th><th>Major</th><th>Minor</th><th>Info</th></tr>
{% for cat, row in by_category.items() %}<tr><td>{{ cat }}</td>{% for s in ['Critical','Major','Minor','Info'] %}<td>{{ row[s] }}</td>{% endfor %}</tr>{% endfor %}
{% if not by_category %}<tr><td colspan="5">No issues found.</td></tr>{% endif %}
</table>

<h2>Issues</h2>
{% for i in r.issues %}
<div class="card {% if i.status == 'dismissed' %}dismissed{% endif %}" style="border-left-color: {{ colors.get(i.severity, '#999') }}">
  <h3><span class="sev" style="background: {{ colors.get(i.severity, '#999') }}"></span>{{ i.issue_id }} &middot; {{ i.title }} &middot; {{ i.severity }}{% if i.status != 'open' %} &middot; <i>{{ i.status }}</i>{% endif %}</h3>
  <div>{{ i.explanation }}</div>
  <div class="kv" style="margin-top:8px">
    <div>Source</div><div><code>{{ i.source }}</code></div>
    <div>Faces</div><div>{{ i.faces|join(', ') if i.faces else 'part level' }}</div>
    {% if i.location_mm %}<div>Location (mm)</div><div>{{ i.location_mm|map('round', 2)|join(', ') }}</div>{% endif %}
    {% if i.measured_value is not none %}<div>Measured / threshold</div><div>{{ '%.4g'|format(i.measured_value) }} {{ i.unit }} (threshold {{ i.threshold }})</div>{% endif %}
    <div>Confidence / priority</div><div>{{ '%.2f'|format(i.confidence) }} / {{ '%.2f'|format(i.priority) }}</div>
    {% if i.comment %}<div>Comment</div><div>{{ i.comment }}</div>{% endif %}
  </div>
  <div class="fix"><b>Suggested fix:</b> {{ i.suggested_fix }}</div>
</div>
{% endfor %}
{% if not r.issues %}<p>No issues found.</p>{% endif %}

{% if r.ml %}
<h2>Machine learning</h2>
<div class="kv">
  <div>Classifier prediction</div><div>{{ r.ml.classifier.predicted }} ({{ '%.1f'|format(100 * r.ml.classifier.confidence) }}%)</div>
  <div>Top contributing features</div><div>{% for t in r.ml.classifier.top_features %}{{ t.feature }} = {{ '%.3g'|format(t.value) }} ({{ '%+.2f'|format(t.contribution) }}){% if not loop.last %}; {% endif %}{% endfor %}</div>
  <div>Anomaly score</div><div>{{ '%.3f'|format(r.ml.anomaly.score) }} (threshold {{ r.ml.anomaly.threshold }})</div>
  {% if r.ml.anomaly.top_deviations %}<div>Unusual features</div><div>{% for t in r.ml.anomaly.top_deviations %}{{ t.feature }} = {{ '%.3g'|format(t.value) }} (normal {{ '%.3g'|format(t.normal_range[0]) }} to {{ '%.3g'|format(t.normal_range[1]) }}){% if not loop.last %}; {% endif %}{% endfor %}</div>{% endif %}
</div>
{% for n in r.notes %}<p class="muted">{{ n }}</p>{% endfor %}
{% endif %}

<h2>Rule checks</h2>
<table><tr><th>Rule</th><th>Name</th><th>Severity</th><th>Threshold</th><th>Status</th></tr>
{% for x in r.rules %}<tr><td>{{ x.rule_id }}</td><td>{{ x.name }}</td><td>{{ x.severity }}</td><td>{{ x.threshold if x.threshold is not none else '' }} {{ x.unit }}</td><td>{{ x.status }}</td></tr>{% endfor %}
</table>

<h2>Metadata</h2>
<div class="kv">
  <div>File</div><div>{{ r.file }}</div>
  <div>SHA-256</div><div><code>{{ r.file_sha256 }}</code></div>
  <div>Input type</div><div>{{ r.input_type }}</div>
  <div>Volume</div><div>{{ '%.1f'|format(r.geometry_summary.volume_mm3) }} mm&sup3;</div>
  <div>Surface area</div><div>{{ '%.1f'|format(r.geometry_summary.area_mm2) }} mm&sup2;</div>
  <div>Bounding box</div><div>{{ r.geometry_summary.bbox_dims|map('round', 2)|join(' &times; ')|safe }} mm</div>
  <div>Faces / edges</div><div>{{ r.geometry_summary.faces }} / {{ r.geometry_summary.edges }}</div>
  <div>Versions</div><div>{% for k, v in r.versions.items() %}{{ k }} {{ v }}{% if not loop.last %}, {% endif %}{% endfor %}</div>
  <div>Processing time</div><div>{{ r.processing_time_s }} s</div>
</div>
<p class="muted" style="margin-top:24px">Generated by GeoValidate {{ r.versions.geovalidate }}. Models are trained on synthetic parts only; treat ML findings as advisory.</p>
</div></body></html>
"""

_env = Environment(autoescape=select_autoescape(["html"]))
_template = _env.from_string(_TEMPLATE)


def to_html(result: dict, analysis=None, include_3d: bool = True) -> str:
    """Self-contained HTML report (the 3D view embeds plotly.js, so it works offline)."""
    figure_html = ""
    if include_3d and analysis is not None:
        from .viz import make_figure

        fig = make_figure(analysis, result.get("issues", []), height=520)
        figure_html = fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False})
    by_category: dict = {}
    for i in result.get("issues", []):
        if i.get("status") == "dismissed":
            continue
        row = by_category.setdefault(i["category"], {"Critical": 0, "Major": 0, "Minor": 0, "Info": 0})
        row[i["severity"]] += 1
    verdict = result.get("verdict", "")
    banner_class = "FAIL" if verdict == "FAIL" else ("PASS" if verdict == "PASS" else "WARN")
    return _template.render(r=result, figure_html=figure_html, by_category=by_category,
                            banner_class=banner_class, colors=SEVERITY_COLORS)
