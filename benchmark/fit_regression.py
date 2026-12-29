# -*- coding: utf-8 -*-
"""
Fits the adaptive score threshold on the raw predictions of a validation run.

For every plate:
    count     = detections with score >= base score
    threshold = slope * count + intercept      (limited to 0..1)
    result    = detections with score >= threshold

slope and intercept are chosen to give the lowest sMAPE.

Standalone: needs only Python and NumPy.

Usage:
    python fit_regression.py raw_predictions.json truth.csv out --score 0.35
    python fit_regression.py raw_predictions.json truth.csv out --score 0.35 \
        --regression -0.0001 0.45
"""

import argparse
import csv
import datetime
import html
import json
import math
import os
import statistics
from string import Template

import numpy as np

# Counts at which the line is searched (as in main/filtering.py)
MIN_COUNT, MAX_COUNT = 10, 300
# Searched rectangle: slope in -MAX_SLOPE..MAX_SLOPE, intercept in 0..1
MAX_SLOPE = 0.003
# Upper end of the heat map colour scale; larger sMAPE values are white
HEAT_MAX = 30


# ----------------------------------------------------------------------
# Report template
# ----------------------------------------------------------------------
REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<title>$title</title>
<style>
  :root { --bg:#ffffff; --fg:#1f2328; --muted:#656d76; --line:#d0d7de; --card:#f6f8fa; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#0d1117; --fg:#e6edf3; --muted:#8b949e; --line:#30363d; --card:#161b22; }
  }
  body { background:var(--bg); color:var(--fg); font-family:system-ui,sans-serif;
         max-width:960px; margin:2rem auto; padding:0 1rem; line-height:1.5; }
  h1 { margin-bottom:0.2rem; }
  h2 { border-bottom:1px solid var(--line); padding-bottom:0.3rem; margin-top:2.5rem; }
  .muted { color:var(--muted); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:0.8rem; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:0.7rem 0.9rem; }
  .card .label { color:var(--muted); font-size:0.8rem; }
  .card .value { font-size:1.4rem; font-weight:600; }
  img { max-width:100%; height:auto; background:#fff; border:1px solid var(--line); border-radius:6px; }
  table { border-collapse:collapse; width:100%; margin:0.5rem 0 1rem; font-size:0.9rem; }
  th, td { border-bottom:1px solid var(--line); padding:0.35rem 0.6rem; text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  .two { display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:1rem; }
</style>
</head>
<body>

<h1>$title</h1>
<p class="muted">Generated $generated</p>

<h2>Summary</h2>
<div class="grid">
  <div class="card"><div class="label">Intercept</div><div class="value">$intercept</div></div>
  <div class="card"><div class="label">Slope</div><div class="value">$slope</div></div>
  <div class="card"><div class="label">sMAPE</div><div class="value">$best_smape</div></div>
  <div class="card"><div class="label">Matched samples</div><div class="value">$matched</div></div>
</div>
<p class="muted">
  Base score threshold: $base_score. Ground-truth counts included: $min to $max (inclusive)
</p>

$given_html
<h2>sMAPE over slope and intercept</h2>
<p>$heat_svg</p>
<p class="muted">White: sMAPE above $heat_max %.</p>

<h2>Relative Bland-Altman plot ($line_label)</h2>
<div class="grid">
  <div class="card"><div class="label">Bias</div><div class="value">$ba_bias %</div></div>
  <div class="card"><div class="label">Lower limit</div><div class="value">$ba_lower %</div></div>
  <div class="card"><div class="label">Upper limit</div><div class="value">$ba_upper %</div></div>
</div>
<p>$ba_svg</p>
<p class="muted">Hover over a point to see the sample name.</p>
<div class="two">
  <div><h3>Over-counted (above the bias)</h3>$ba_above_table</div>
  <div><h3>Under-counted (below the bias)</h3>$ba_below_table</div>
</div>

<h2>Deming regression ($line_label)</h2>
<div class="grid">
  <div class="card"><div class="label">Slope</div><div class="value">$dm_slope</div></div>
  <div class="card"><div class="label">Intercept (colonies)</div><div class="value">$dm_intercept</div></div>
  <div class="card"><div class="label">Delta</div><div class="value">$delta</div></div>
</div>
<p>$deming_svg</p>
<div class="two">
  <div><h3>Over-counted (above the line)</h3>$dm_above_table</div>
  <div><h3>Under-counted (below the line)</h3>$dm_below_table</div>
</div>

</body>
</html>"""


# ----------------------------------------------------------------------
# Loading and sMAPE (from validation.py)
# ----------------------------------------------------------------------
def smape(pred: dict, truth: dict, min: int, max: int, verbose: bool = True) -> float:
    """
    Symmetric mean absolute percentage error (0-200 scale).

    pred, truth : dicts of sample name -> colony count (int).
                  Only sample names present in both are used.
    min, max    : inclusive integer limits applied to the ground-truth counts.
    verbose     : print the number of matched and used samples.
    """
    matched = truth.keys() & pred.keys()
    if verbose:
        print(f"Matched samples: {len(matched)} "
              f"(truth: {len(truth)}, predictions: {len(pred)})")

    scores = []
    for name in matched:
        t, p = truth[name], pred[name]
        if not (min <= t <= max):
            continue
        if t == 0 and p == 0:                  # 0/0 is undefined
            continue
        scores.append(200 * abs(p - t) / (t + p))

    if verbose:
        print(f"Used in calculation: {len(scores)}")

    if not scores:
        raise ValueError("No observations remain after matching and filtering.")
    return sum(scores) / len(scores)


def load_json(path: str) -> dict:
    """
    Reads a COCO-format json.

    If every annotation has a "score", returns
    {file_name_without_extension: [(annotation_id, score), ...]}.

    If no annotation has a "score", returns
    {file_name_without_extension: number_of_detections}, the same structure
    as load_csv().

    Images without annotations are kept (empty list or count of 0).
    File names are stripped and converted to upper case, so that matching
    with load_csv() is case-insensitive.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    id_to_name = {}
    by_image = {}
    for img in data["images"]:
        name = img["file_name"].rsplit(".", 1)[0].strip().upper()
        if name in by_image:
            raise ValueError(f"Duplicate file name: {name}")
        id_to_name[img["id"]] = name
        by_image[name] = []

    annotations = data["annotations"]
    n_scored = sum("score" in ann for ann in annotations)
    if 0 < n_scored < len(annotations):
        raise ValueError(f"Only {n_scored} of {len(annotations)} annotations "
                         f"have a 'score'.")
    has_scores = n_scored > 0

    for ann in annotations:
        image_id = ann["image_id"]
        if image_id not in id_to_name:
            raise ValueError(f"image_id {image_id} is not listed in 'images'.")
        item = (ann["id"], ann["score"]) if has_scores else ann["id"]
        by_image[id_to_name[image_id]].append(item)

    if has_scores:
        return by_image
    return {name: len(items) for name, items in by_image.items()}


def load_csv(
    path: str,
    key_type=str,
    has_header: bool = True,
    id_col: int | str = 0,
    count_col: int | str = 1,
) -> dict:
    """
    Reads a csv and returns {image_id: count}.

    key_type   : type applied to image_id (str or int).
    has_header : skip the first row if True.
    id_col     : column holding the image_id (default: first column).
    count_col  : column holding the count (default: second column).

    Image ids are stripped and converted to upper case before key_type is
    applied, so that matching is case-insensitive.
    Columns may be given as a zero-based index (int) or as a header name (str).
    Header names require has_header=True. Counts are returned as float.
    """
    counts = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None) if has_header else None

        def resolve(col):
            if isinstance(col, int):
                return col
            if header is None:
                raise ValueError("Column names require has_header=True")
            names = [h.strip() for h in header]
            if col not in names:
                raise ValueError(f"Column '{col}' not found in header: {names}")
            return names.index(col)

        id_idx, count_idx = resolve(id_col), resolve(count_col)

        for row in reader:
            if not row:                        # skip blank lines
                continue
            image_id = key_type(row[id_idx].strip().upper())
            if image_id in counts:
                raise ValueError(f"Duplicate image_id: {image_id}")
            counts[image_id] = float(row[count_idx])
    return counts


# ----------------------------------------------------------------------
# Plots (from validation_report.py)
# ----------------------------------------------------------------------
_SVG_STYLE = """<style>
svg.pl-root{--pl-bg:#ffffff;--pl-fg:#1f2328;--pl-muted:#656d76;--pl-grid:#e1e4e8;--pl-axis:#8c959f;--pl-point:#1f77b4;--pl-accent:#d1242f;--pl-outlier:#f0883e}
@media (prefers-color-scheme:dark){svg.pl-root{--pl-bg:#0d1117;--pl-fg:#e6edf3;--pl-muted:#8b949e;--pl-grid:#262c36;--pl-axis:#6e7681;--pl-point:#58a6ff;--pl-accent:#ff7b72;--pl-outlier:#ffa657}}
.pl-bg{fill:var(--pl-bg)}
.pl-text{fill:var(--pl-fg);font:12px system-ui,sans-serif}
.pl-title{font-size:14px;font-weight:600}
.pl-small{font-size:10px}
.pl-grid{stroke:var(--pl-grid);stroke-width:1}
.pl-axis{stroke:var(--pl-axis);stroke-width:1;fill:none}
.pl-line{stroke:var(--pl-point);stroke-width:1.5;fill:none}
.pl-point{fill:var(--pl-point);fill-opacity:.7}
.pl-given{fill:#e7298a;stroke:#000000;stroke-width:1}
.pl-outlier{fill:var(--pl-outlier);stroke:var(--pl-fg);stroke-width:.5}
.pl-accent{stroke:var(--pl-accent);stroke-width:1.5;fill:none}
.pl-accent-fill{fill:var(--pl-accent)}
.pl-ref{stroke:var(--pl-muted);stroke-width:1;stroke-dasharray:5 4;fill:none}
</style>"""


def _f(v: float) -> str:
    return f"{v:.1f}"


def _padded(values: list, pad: float = 0.05) -> tuple:
    """(low, high) of the values, widened by pad on each side."""
    lo, hi = min(values), max(values)
    if hi == lo:
        lo, hi = lo - 1, hi + 1
    margin = (hi - lo) * pad
    return lo - margin, hi + margin


def _nice_ticks(lo: float, hi: float, target: int = 6) -> list:
    """Round tick positions (1, 2 or 5 times a power of ten) inside [lo, hi]."""
    raw = (hi - lo) / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for factor in (1, 2, 5, 10):
        step = factor * magnitude
        if step >= raw:
            break
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [round(i * step, 10) for i in range(first, last + 1)]


class _Plot:
    """Minimal SVG scatter/line plot: axes, grid, ticks, legend below the plot."""
    LEFT, RIGHT, TOP, BOTTOM, ROW = 70, 20, 40, 55, 18

    def __init__(self, width, height, xlim, ylim, xlabel, ylabel, title):
        self.w, self.h = width, height
        self.xlim, self.ylim = xlim, ylim
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.body, self.legend = [], []

    def px(self, x):
        x0, x1 = self.xlim
        return self.LEFT + (x - x0) / (x1 - x0) * (self.w - self.LEFT - self.RIGHT)

    def py(self, y):
        y0, y1 = self.ylim
        return self.h - self.BOTTOM - (y - y0) / (y1 - y0) * (self.h - self.TOP - self.BOTTOM)

    def line(self, x1, y1, x2, y2, cls):
        self.body.append(
            f'<line class="{cls}" x1="{_f(self.px(x1))}" y1="{_f(self.py(y1))}" '
            f'x2="{_f(self.px(x2))}" y2="{_f(self.py(y2))}"/>')

    def polyline(self, xs, ys, cls):
        pts = " ".join(f"{_f(self.px(x))},{_f(self.py(y))}" for x, y in zip(xs, ys))
        self.body.append(f'<polyline class="{cls}" points="{pts}"/>')

    def dot(self, x, y, cls, r=3, tip=""):
        title = f"<title>{html.escape(tip)}</title>" if tip else ""
        self.body.append(f'<circle class="{cls}" cx="{_f(self.px(x))}" '
                         f'cy="{_f(self.py(y))}" r="{r}">{title}</circle>')

    def text(self, x, y, label):
        """Small label beside a point; flips to the left near the right edge."""
        px = self.px(x)
        anchor, dx = ("end", -6) if px > self.w * 0.8 else ("start", 6)
        self.body.append(
            f'<text class="pl-text pl-small" x="{_f(px + dx)}" '
            f'y="{_f(self.py(y) - 5)}" text-anchor="{anchor}">{html.escape(label)}</text>')

    def add_legend(self, marker, cls, label):
        self.legend.append((marker, cls, label))

    def svg(self) -> str:
        total = self.h + (self.ROW * len(self.legend) + 10 if self.legend else 0)
        left, right = self.LEFT, self.w - self.RIGHT
        top, bottom = self.TOP, self.h - self.BOTTOM
        mid_y = (top + bottom) / 2

        o = [f'<svg xmlns="http://www.w3.org/2000/svg" class="pl-root" '
             f'viewBox="0 0 {self.w} {total}" width="{self.w}" height="{total}" '
             f'style="max-width:100%;height:auto" role="img">',
             _SVG_STYLE,
             f'<rect class="pl-bg" width="{self.w}" height="{total}"/>']

        for t in _nice_ticks(*self.xlim):
            x = _f(self.px(t))
            o.append(f'<line class="pl-grid" x1="{x}" y1="{top}" x2="{x}" y2="{bottom}"/>')
            o.append(f'<text class="pl-text pl-small" x="{x}" y="{bottom + 16}" '
                     f'text-anchor="middle">{t:g}</text>')
        for t in _nice_ticks(*self.ylim):
            y = _f(self.py(t))
            o.append(f'<line class="pl-grid" x1="{left}" y1="{y}" x2="{right}" y2="{y}"/>')
            o.append(f'<text class="pl-text pl-small" x="{left - 8}" y="{_f(self.py(t) + 3)}" '
                     f'text-anchor="end">{t:g}</text>')

        o += self.body
        o.append(f'<rect class="pl-axis" x="{left}" y="{top}" '
                 f'width="{right - left}" height="{bottom - top}"/>')
        if self.title:
            o.append(f'<text class="pl-text pl-title" x="{left}" y="24">'
                     f'{html.escape(self.title)}</text>')
        o.append(f'<text class="pl-text" x="{(left + right) / 2}" y="{bottom + 40}" '
                 f'text-anchor="middle">{html.escape(self.xlabel)}</text>')
        o.append(f'<text class="pl-text" transform="rotate(-90 18 {mid_y})" x="18" y="{mid_y}" '
                 f'text-anchor="middle">{html.escape(self.ylabel)}</text>')

        for i, (marker, cls, label) in enumerate(self.legend):
            yc = self.h + 6 + i * self.ROW + 9
            if marker == "line":
                o.append(f'<line class="{cls}" x1="{left}" y1="{yc}" x2="{left + 20}" y2="{yc}"/>')
            else:
                o.append(f'<circle class="{cls}" cx="{left + 10}" cy="{yc}" r="4"/>')
            o.append(f'<text class="pl-text" x="{left + 28}" y="{yc + 4}">{html.escape(label)}</text>')

        o.append("</svg>")
        return "\n".join(o)


def _tip(name, t, p, value, unit):
    return f"{name}: truth {t:g}, prediction {p:g}, {value:+.1f} {unit}"


def _ba_rows(pred: dict, truth: dict, min: int, max: int) -> list:
    """
    Builds the points of a relative Bland-Altman plot as a list of
    (sample_name, truth, prediction, mean, relative_difference_in_per_cent).

    pred, truth : dicts of sample name -> count. Only names present in both are used.
    min, max    : inclusive integer limits applied to the ground-truth counts.
    """
    rows = []
    for name in truth.keys() & pred.keys():
        t, p = truth[name], pred[name]
        if not (min <= t <= max):
            continue
        if t == 0 and p == 0:                  # relative difference undefined
            continue
        mean = (p + t) / 2
        rows.append((name, t, p, mean, 100 * (p - t) / mean))

    if len(rows) < 2:
        raise ValueError("At least two observations are required.")
    return rows


def _split_outliers(rows: list, bias: float, n: int) -> tuple:
    """Returns the n rows furthest above and the n furthest below the bias."""
    ordered = sorted(rows, key=lambda row: row[4])
    above = [row for row in reversed(ordered) if row[4] > bias][:n]
    below = [row for row in ordered if row[4] < bias][:n]
    return above, below


def svg_ba(pred: dict, truth: dict, min: int, max: int,
           title: str = None, n_outliers: int = 0) -> tuple:
    """
    Returns (svg, bias, lower_limit, upper_limit, above, below).
    See render_ba() for the meaning of the arguments and the lists.
    """
    rows = _ba_rows(pred, truth, min, max)
    diffs = [row[4] for row in rows]

    bias = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    upper, lower = bias + 1.96 * sd, bias - 1.96 * sd

    plot = _Plot(800, 480,
                 _padded([row[3] for row in rows]),         # xlim
                 _padded(diffs + [lower, upper]),           # ylim
                 "Mean of prediction and ground truth (colonies)",   # xlabel
                 "Relative difference (%)",                          # ylabel
                 "Relative Bland-Altman plot" if title is None else title)
    x0, x1 = plot.xlim
    plot.line(x0, upper, x1, upper, "pl-ref")
    plot.line(x0, lower, x1, lower, "pl-ref")
    plot.line(x0, bias, x1, bias, "pl-accent")
    for name, t, p, mean, diff in rows:
        plot.dot(mean, diff, "pl-point", 3, _tip(name, t, p, diff, "%"))

    above, below = [], []
    if n_outliers > 0:
        above_rows, below_rows = _split_outliers(rows, bias, n_outliers)
        for name, t, p, mean, diff in above_rows + below_rows:
            plot.dot(mean, diff, "pl-outlier", 4.5, _tip(name, t, p, diff, "%"))
            plot.text(mean, diff, name)
        above = [(r[0], r[1], r[2], r[4]) for r in above_rows]
        below = [(r[0], r[1], r[2], r[4]) for r in below_rows]
        plot.add_legend("dot", "pl-outlier", f"Outliers ({n_outliers} per side)")

    plot.add_legend("line", "pl-accent", f"Bias: {bias:.2f} %")
    plot.add_legend("line", "pl-ref", f"Upper limit: {upper:.2f} %")
    plot.add_legend("line", "pl-ref", f"Lower limit: {lower:.2f} %")
    return plot.svg(), bias, lower, upper, above, below


def _deming_fit(xs: list, ys: list, delta: float) -> tuple:
    """Returns (slope, intercept) of the Deming regression."""
    count = len(xs)
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / (count - 1)
    syy = sum((y - my) ** 2 for y in ys) / (count - 1)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (count - 1)
    if sxy == 0:
        raise ValueError("Covariance is zero; the Deming slope is undefined.")
    d = syy - delta * sxx
    slope = (d + math.sqrt(d ** 2 + 4 * delta * sxy ** 2)) / (2 * sxy)
    return slope, my - slope * mx


def svg_deming(pred: dict, truth: dict, min: int, max: int,
               title: str = None, n_outliers: int = 0,
               delta: float = 1.0) -> tuple:
    """
    Returns (svg, slope, intercept, above, below).
    See render_deming() for the meaning of the arguments and the lists.
    """
    if delta <= 0:
        raise ValueError("'delta' must be positive.")

    rows = _ba_rows(pred, truth, min, max)
    xs = [row[1] for row in rows]                 # ground truth
    ys = [row[2] for row in rows]                 # prediction
    slope, intercept = _deming_fit(xs, ys, delta)

    xa, xb = sorted(xs)[0], sorted(xs)[-1]
    ya, yb = intercept + slope * xa, intercept + slope * xb
    lim = _padded(xs + ys + [ya, yb])             # same limits on both axes

    plot = _Plot(600, 600, lim, lim, "Ground truth (colonies)",
             "Prediction (colonies)",
             "Deming regression" if title is None else title)
    plot.line(lim[0], lim[0], lim[1], lim[1], "pl-ref")
    plot.line(xa, ya, xb, yb, "pl-accent")
    for name, t, p, _, _ in rows:
        plot.dot(t, p, "pl-point", 3,
                 _tip(name, t, p, p - (intercept + slope * t), "colonies from the line"))

    above, below = [], []
    if n_outliers > 0:
        fit_rows = [(name, t, p, t, p - (intercept + slope * t))
                    for name, t, p, _, _ in rows]
        above_rows, below_rows = _split_outliers(fit_rows, 0.0, n_outliers)
        for name, t, p, _, resid in above_rows + below_rows:
            plot.dot(t, p, "pl-outlier", 4.5,
                     _tip(name, t, p, resid, "colonies from the line"))
            plot.text(t, p, name)
        above = [(r[0], r[1], r[2], r[4]) for r in above_rows]
        below = [(r[0], r[1], r[2], r[4]) for r in below_rows]
        plot.add_legend("dot", "pl-outlier", f"Outliers ({n_outliers} per side)")

    plot.add_legend("line", "pl-accent", f"Deming: y = {slope:.3f}x {intercept:+.2f}")
    plot.add_legend("line", "pl-ref", "Identity (y = x)")
    return plot.svg(), slope, intercept, above, below


def _outlier_table(items: list, value_header: str, fmt: str) -> str:
    """HTML table of (sample_name, truth, prediction, value) tuples."""
    if not items:
        return '<p class="muted">None.</p>'
    rows = "".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{t:g}</td><td>{p:g}</td>"
        f"<td>{v:{fmt}}</td></tr>"
        for name, t, p, v in items)
    return (f"<table><tr><th>Sample</th><th>Truth</th><th>Prediction</th>"
            f"<th>{value_header}</th></tr>{rows}</table>")


def build_report(out_path, pred, truth, min, max, summary, n_outliers=5):
    """Writes the HTML report."""
    ba_svg, bias, lower, upper, ba_above, ba_below = svg_ba(
        pred, truth, min, max, "", n_outliers)
    try:
        deming_svg, slope, intercept, dm_above, dm_below = svg_deming(
            pred, truth, min, max, "", n_outliers)
        dm_slope, dm_intercept = f"{slope:.3f}", f"{intercept:+.2f}"
    except ValueError as e:      # e.g. the line leaves no detections at all
        deming_svg = f'<span class="muted">{html.escape(str(e))}</span>'
        dm_slope = dm_intercept = "N/A"
        dm_above, dm_below = [], []

    values = {
        "title": "Adaptive threshold calibration",
        "generated": datetime.datetime.now().strftime("%d %B %Y, %H:%M"),
        "matched": len(truth.keys() & pred.keys()),
        "min": min,
        "max": max,
        "ba_bias": f"{bias:+.2f}",
        "ba_lower": f"{lower:.2f}",
        "ba_upper": f"{upper:.2f}",
        "ba_above_table": _outlier_table(ba_above, "Difference (%)", "+.1f"),
        "ba_below_table": _outlier_table(ba_below, "Difference (%)", "+.1f"),
        "dm_slope": dm_slope,
        "dm_intercept": dm_intercept,
        "delta": "1",
        "dm_above_table": _outlier_table(dm_above, "Residual (colonies)", "+.1f"),
        "dm_below_table": _outlier_table(dm_below, "Residual (colonies)", "+.1f"),
        "ba_svg": ba_svg,
        "deming_svg": deming_svg,
        **summary,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(Template(REPORT_TEMPLATE).safe_substitute(values))
    print(f"Report written: {out_path}")


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------
def smape_grid(prediction, truth, score, slopes, intercepts,
               min_truth, max_truth):
    """sMAPE of every (slopes[i], intercepts[i]) line."""
    total = np.zeros_like(slopes)
    used = 0
    for name in sorted(truth.keys() & prediction.keys()):
        true = truth[name]
        if not (min_truth <= true <= max_truth):
            continue
        scores = np.sort([s for _, s in prediction[name]])
        count = np.count_nonzero(scores >= score)        # first pass
        thresholds = np.clip(slopes * count + intercepts, 0.0, 1.0)
        pred = len(scores) - np.searchsorted(scores, thresholds, side="left")
        denominator = true + pred
        total += np.divide(200 * np.abs(pred - true), denominator,
                           out=np.zeros_like(total), where=denominator != 0)
        used += 1

    if not used:
        raise ValueError("No observations remain after matching and filtering.")
    return total / used


def fit_line(prediction, truth, score, min_truth, max_truth, step=0.005):
    """
    Grid search over the whole slope-intercept rectangle. step is the
    intercept step; the slope step changes the threshold by the same amount
    between MIN_COUNT and MAX_COUNT.

    Returns (slope, intercept). Among equally good lines the flattest one,
    then the one with the lowest intercept, is returned.
    """
    slope_step = step / (MAX_COUNT - MIN_COUNT)
    n = int(np.ceil(MAX_SLOPE / slope_step))
    slope_axis = np.round(np.arange(-n, n + 1) * slope_step, 8)
    intercept_axis = np.round(np.arange(0, 1 + step / 2, step), 6)
    slopes, intercepts = (a.ravel() for a in
                          np.meshgrid(slope_axis, intercept_axis))

    mean = smape_grid(prediction, truth, score, slopes, intercepts,
                      min_truth, max_truth)
    best = np.flatnonzero(mean <= mean.min() + 1e-9)
    best = best[np.lexsort((intercepts[best], np.abs(slopes[best])))[0]]
    return float(slopes[best]), float(intercepts[best])


def _heat_colour(f):
    """Colour for f in 0..1: dark blue (low) over green to yellow (high)."""
    stops = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98),
             (253, 231, 37)]
    k = min(int(f * 4), 3)
    w = f * 4 - k
    return "#" + "".join(f"{round(a + (b - a) * w):02x}"
                         for a, b in zip(stops[k], stops[k + 1]))


def svg_heat(prediction, truth, score, slope, intercept, min_truth, max_truth,
             cells=120, given=None, matrix_path=None):
    """
    sMAPE over slope (x) and intercept (y), with the chosen line marked.
    Covers the whole searched rectangle; colours run linearly from
    sMAPE 0 to HEAT_MAX.
    """
    x_max = MAX_SLOPE
    y_lim = (0.0, 1.0)
    if given:                       # keep a line outside the search area visible
        x_max = max(x_max, 1.05 * abs(given[0]))
        y_lim = (min(0.0, given[1] - 0.05) if given[1] < 0 else 0.0,
                 max(1.0, given[1] + 0.05) if given[1] > 1 else 1.0)
    x_lim = (-x_max, x_max)
    dx = (x_lim[1] - x_lim[0]) / cells
    dy = (y_lim[1] - y_lim[0]) / cells
    x, y = (a.ravel() for a in np.meshgrid(
        x_lim[0] + dx * (np.arange(cells) + 0.5),
        y_lim[0] + dy * (np.arange(cells) + 0.5)))
    values = smape_grid(prediction, truth, score, x, y, min_truth, max_truth)

    if matrix_path:    # rows: intercept, columns: slope, cells: sMAPE
        with open(matrix_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["intercept/slope"]
                            + [f"{v:.8f}" for v in x[:cells]])
            for row, value in zip(values.reshape(cells, cells), y[::cells]):
                writer.writerow([f"{value:.6f}"]
                                + [f"{v:.4f}" for v in row])

    plot = _Plot(800, 560, x_lim, y_lim, "Slope", "Intercept", "")
    plot.RIGHT = 100                                   # room for colour bar
    for cx, cy, value in zip(x, y, values):
        left, top = plot.px(cx - dx / 2), plot.py(cy + dy / 2)
        width = plot.px(cx + dx / 2) - left
        height = plot.py(cy - dy / 2) - top
        plot.body.append(
            f'<rect x="{_f(left)}" y="{_f(top)}" width="{width + 0.5:.1f}" '
            f'height="{height + 0.5:.1f}" '
            f'fill="{_heat_colour(value / HEAT_MAX) if value <= HEAT_MAX else "#ffffff"}"/>')

    # colour bar
    bar_x, bar_top = plot.w - 80, plot.TOP
    bar_h = plot.h - plot.TOP - plot.BOTTOM
    for k in range(50):
        plot.body.append(
            f'<rect x="{bar_x}" y="{_f(bar_top + bar_h * (49 - k) / 50)}" '
            f'width="14" height="{bar_h / 50 + 0.5:.1f}" '
            f'fill="{_heat_colour(k / 49)}"/>')
    for f in (0, 0.25, 0.5, 0.75, 1):
        plot.body.append(
            f'<text class="pl-text pl-small" x="{bar_x + 20}" '
            f'y="{_f(bar_top + bar_h * (1 - f) + 3)}">'
            f'{f * HEAT_MAX:g}</text>')
    plot.body.append(f'<text class="pl-text pl-small" x="{bar_x}" '
                     f'y="{bar_top - 8}">sMAPE (%)</text>')

    plot.dot(slope, intercept, "pl-outlier", 6,
             f"slope {slope:.8f}, intercept {intercept:.6f}")
    plot.add_legend("dot", "pl-outlier",
                    f"Optimal: slope = {slope:.8f}, intercept = {intercept:.6f}")
    if given:
        plot.dot(given[0], given[1], "pl-given", 6,
                 f"slope {given[0]:.8f}, intercept {given[1]:.6f}")
        plot.add_legend("dot", "pl-given",
                        f"Given: slope = {given[0]:.8f}, "
                        f"intercept = {given[1]:.6f}")
    return plot.svg()


def apply_line(prediction, score, slope, intercept):
    """Returns {sample name: count} after the adaptive threshold."""
    counts = {}
    for name, items in prediction.items():
        first = sum(s >= score for _, s in items)
        threshold = min(1.0, max(0.0, slope * first + intercept))
        counts[name] = sum(s >= threshold for _, s in items)
    return counts


def main():
    p = argparse.ArgumentParser(
        description="Fit slope and intercept of the adaptive score threshold.")
    p.add_argument("pred_path", help="raw_predictions.json of a validation run")
    p.add_argument("truth_path", help="ground-truth CSV file")
    p.add_argument("output_path", help="folder for the report")
    p.add_argument("--score", type=float, required=True,
                   help="base score threshold used for the first count")
    p.add_argument("--regression", type=float, nargs=2, default=None,
                   metavar=("SLOPE", "INTERCEPT"),
                   help="also evaluate this line; the Bland-Altman and Deming "
                        "plots then show its results")
    p.add_argument("--min", type=int, default=11, help="default: 11")
    p.add_argument("--max", type=int, default=300, help="default: 300")
    p.add_argument("--step", type=float, default=0.005,
                   help="search step (default: 0.005)")
    args = p.parse_args()

    prediction = load_json(args.pred_path)
    truth = load_csv(args.truth_path)

    slope, intercept = fit_line(prediction, truth, args.score,
                                args.min, args.max, step=args.step)
    pred = apply_line(prediction, args.score, slope, intercept)
    best_smape = smape(pred, truth, args.min, args.max)

    print(f"Slope:     {slope:.8f}")
    print(f"Intercept: {intercept:.6f}")
    print(f"sMAPE:     {best_smape:.2f}")
    if abs(slope) >= MAX_SLOPE or not 0 < intercept < 1:
        print("WARNING: the chosen line is on the edge of the searched area.")

    line_label = "for the optimal line"
    given_html = ""
    if args.regression:
        given_slope, given_intercept = args.regression
        # from here on pred, and so both plots, belong to the given line
        pred = apply_line(prediction, args.score,
                          given_slope, given_intercept)
        given_smape = smape(pred, truth, args.min, args.max, verbose=False)
        difference = given_smape - best_smape
        line_label = "for the given line"
        cards = [("Intercept", f"{given_intercept:.6f}"),
                 ("Slope", f"{given_slope:.8f}"),
                 ("sMAPE", f"{given_smape:.2f}"),
                 ("Difference from optimal sMAPE", f"{difference:+.2f}")]
        given_html = "<h2>Given line</h2>\n<div class=\"grid\">" + "".join(
            f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div></div>'
            for label, value in cards) + "</div>"
        print(f"Given line sMAPE: {given_smape:.2f} "
              f"({difference:+.2f} from optimal)")

    os.makedirs(args.output_path, exist_ok=True)
    build_report(
        os.path.join(args.output_path, "regression_report.html"),
        pred, truth, args.min, args.max,
        summary={"heat_max": f"{HEAT_MAX:g}",
                 "heat_svg": svg_heat(prediction, truth, args.score, slope,
                                      intercept, args.min, args.max,
                                      given=args.regression,
                                      matrix_path=os.path.join(
                                          args.output_path, "heatmap.csv")),
                 "given_html": given_html,
                 "line_label": line_label,
                 "slope": f"{slope:.8f}",
                 "intercept": f"{intercept:.6f}",
                 "best_smape": f"{best_smape:.2f}",
                 "base_score": f"{args.score:g}"})


if __name__ == "__main__":
    main()