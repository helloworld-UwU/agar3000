"""Overlays sMAPE-against-threshold curves from any number of CSV files.

Usage:
    python plot_smape.py model_a.csv model_b.csv -o plots/smape.svg
    python plot_smape.py a.csv b.csv -u mean -w 120 80 -o plots/smape.svg
"""

import argparse
import csv
import html
import math
import pathlib
import tempfile
import webbrowser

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


def _output(svg: str, path: str = None) -> None:
    """Saves the svg to path, or opens it in the default browser if path is None."""
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False,
                                     encoding="utf-8") as f:
        f.write('<!DOCTYPE html><html><head><meta charset="utf-8"></head>'
                f'<body style="margin:0">{svg}</body></html>')
    webbrowser.open(pathlib.Path(f.name).as_uri())

# (light mode, dark mode)
_COLOURS = [("#1f77b4", "#58a6ff"), ("#d1242f", "#ff7b72"), ("#2ca02c", "#56d364"),
            ("#f0883e", "#ffa657"), ("#9467bd", "#bc8cff"), ("#8c564b", "#c9a08f"),
            ("#e377c2", "#f778ba"), ("#17a2a2", "#39d0d0")]
_DASHES = ["none", "8 4", "2 3"]      # changes once all colours have been used


def _read_csv(path, threshold_col: str, smape_col: str) -> dict:
    """Returns {threshold: smape} from one CSV file."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        missing = {threshold_col, smape_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} lacks column(s): {', '.join(sorted(missing))}")
        results = {float(row[threshold_col]): float(row[smape_col]) for row in reader}
    if not results:
        raise ValueError(f"{path} contains no data.")
    return results


def _series_style(n: int) -> str:
    """CSS classes pl-sI (line) and pl-dI (dot) for n series."""
    light, dark = [], []
    for i in range(n):
        day, night = _COLOURS[i % len(_COLOURS)]
        dash = _DASHES[(i // len(_COLOURS)) % len(_DASHES)]
        light.append(f".pl-s{i}{{stroke:{day};stroke-width:1.5;fill:none;"
                     f"stroke-dasharray:{dash}}}.pl-d{i}{{fill:{day}}}")
        dark.append(f".pl-s{i}{{stroke:{night}}}.pl-d{i}{{fill:{night}}}")
    return (f"<style>{''.join(light)}"
            f"@media (prefers-color-scheme:dark){{{''.join(dark)}}}</style>")


def _interpolate(results: dict, t: float) -> float:
    """sMAPE at threshold t, linearly interpolated between measured thresholds."""
    if t in results:
        return results[t]
    lo = max(x for x in results if x < t)
    hi = min(x for x in results if x > t)
    return results[lo] + (t - lo) / (hi - lo) * (results[hi] - results[lo])


def unified_threshold(series: list, method: str = "mean", weights: list = None) -> tuple:
    """
    Selects one threshold for all files.

    series  : list of {threshold: smape}, one per file.
    method  : "mean" minimises the weighted mean sMAPE;
              "regret" minimises the largest loss relative to a file's own optimum.
    weights : one weight per file (e.g. image counts); only for "mean".

    Only the range covered by all files is searched (no extrapolation).
    Returns (threshold, weighted_mean_smape, [(smape, regret) per file]).
    """
    if method not in ("mean", "regret"):
        raise ValueError("'method' must be 'mean' or 'regret'.")
    if weights is None:
        weights = [1.0] * len(series)
    elif method == "regret":
        raise ValueError("Weights apply only to the 'mean' method.")
    if len(weights) != len(series) or any(w <= 0 for w in weights):
        raise ValueError("Provide one positive weight per CSV file.")

    low = max(min(s) for s in series)
    high = min(max(s) for s in series)
    grid = sorted({t for s in series for t in s if low <= t <= high})
    if not grid:
        raise ValueError("The CSV files have no overlapping threshold range.")

    # Regret is measured against each file's optimum over its full curve
    minima = [min(s.values()) for s in series]

    def mean(t):
        return sum(w * _interpolate(s, t) for s, w in zip(series, weights)) / sum(weights)

    def max_regret(t):
        return max(_interpolate(s, t) - m for s, m in zip(series, minima))

    best = min(grid, key=mean if method == "mean" else max_regret)
    per_file = [(_interpolate(s, best), _interpolate(s, best) - m)
                for s, m in zip(series, minima)]
    return best, mean(best), per_file


def svg_smape_csvs(*csv_paths, labels: list = None,
                   title: str = "sMAPE against score threshold",
                   threshold_col: str = "threshold",
                   smape_col: str = "smape",
                   unified: str = None, weights: list = None) -> str:
    """Returns the combined plot as an svg string."""
    if not csv_paths:
        raise ValueError("At least one CSV file is required.")
    if labels is None:
        labels = [pathlib.Path(p).stem for p in csv_paths]
    if len(labels) != len(csv_paths):
        raise ValueError("The number of labels must match the number of CSV files.")

    series = [_read_csv(p, threshold_col, smape_col) for p in csv_paths]
    plot = _Plot(800, 480,
                 _padded([t for s in series for t in s], 0.02),
                 _padded([v for s in series for v in s.values()]),
                 "Score threshold", "sMAPE (%)", title)

    for i, (results, label) in enumerate(zip(series, labels)):
        thresholds = sorted(results)
        best = min(thresholds, key=results.get)
        plot.polyline(thresholds, [results[t] for t in thresholds], f"pl-s{i}")
        plot.dot(best, results[best], f"pl-d{i}", 5,
                 f"{label}: threshold {best:g}, sMAPE {results[best]:.2f}")
        plot.add_legend("line", f"pl-s{i}",
                        f"{label} (best: threshold = {best:g}, sMAPE = {results[best]:.2f})")

    if unified:
        best, mean_value, per_file = unified_threshold(series, unified, weights)
        plot.line(best, plot.ylim[0], best, plot.ylim[1], "pl-ref")
        plot.add_legend("line", "pl-ref",
                        f"Unified ({unified}): threshold = {best:g}, "
                        f"mean sMAPE = {mean_value:.2f}")
        print(f"Unified threshold ({unified}): {best:g}, mean sMAPE = {mean_value:.2f}")
        for label, (value, regret) in zip(labels, per_file):
            print(f"  {label}: sMAPE = {value:.2f}, regret = {regret:.2f}")
    elif weights:
        raise ValueError("Weights require a unified-threshold method.")

    return plot.svg().replace("</svg>", _series_style(len(series)) + "\n</svg>")


def render_smape_csvs(*csv_paths, path: str = None, **kwargs) -> None:
    """
    Plots sMAPE against threshold for all CSV files in one figure.

    path   : svg file to write. If None, the plot opens in the web browser.
    kwargs : labels, title, threshold_col, smape_col, unified, weights
             (see svg_smape_csvs).
    """
    if path:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    _output(svg_smape_csvs(*csv_paths, **kwargs), path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot sMAPE against score threshold for one or more CSV files.")
    parser.add_argument("csv_files", nargs="+", help="input CSV files")
    parser.add_argument("-o", "--output",
                        help="output SVG file (default: open in the web browser)")
    parser.add_argument("-l", "--labels", nargs="+",
                        help="legend labels, one per CSV file (default: file names)")
    parser.add_argument("-t", "--title", default="sMAPE against score threshold",
                        help="plot title")
    parser.add_argument("--threshold-col", default="threshold",
                        help="threshold column name (default: %(default)s)")
    parser.add_argument("--smape-col", default="smape",
                        help="sMAPE column name (default: %(default)s)")
    parser.add_argument("-u", "--unified", choices=["mean", "regret"],
                        help="select and mark one threshold for all files")
    parser.add_argument("-w", "--weights", nargs="+", type=float,
                        help="one weight per CSV file, e.g. image counts (with -u mean)")
    args = parser.parse_args()

    try:
        render_smape_csvs(*args.csv_files, path=args.output, labels=args.labels,
                          title=args.title, threshold_col=args.threshold_col,
                          smape_col=args.smape_col, unified=args.unified,
                          weights=args.weights)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()