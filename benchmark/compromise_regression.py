# -*- coding: utf-8 -*-
"""
Finds one slope and intercept that suit several datasets, using the
heatmap.csv files written by fit_regression.py.

The loss of a dataset is its sMAPE at a line minus its own lowest sMAPE.
  --mode worst : smallest possible largest loss (default)
  --mode mean  : smallest mean loss (every file has the same weight)

Usage:
    python compromise_regression.py epi/heatmap.csv tra/heatmap.csv
"""

import argparse
import csv
import sys

import numpy as np


def load_heatmap(path):
    """Returns (slopes, intercepts, smape[intercept, slope])."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0][0] != "intercept/slope":
        raise ValueError(f"{path} is not a heatmap.csv of fit_regression.py")
    slopes = np.array(rows[0][1:], dtype=float)
    data = np.array(rows[1:], dtype=float)
    return slopes, data[:, 0], data[:, 1:]


def find_compromise(maps, mode):
    """
    maps : array (files, intercepts, slopes) of sMAPE.
    Returns (row, column) of the best compromise. Ties are decided by the
    other criterion.
    """
    loss = maps - maps.min(axis=(1, 2), keepdims=True)
    worst, mean = loss.max(axis=0), loss.mean(axis=0)
    first, second = (worst, mean) if mode == "worst" else (mean, worst)
    best = np.lexsort((second.ravel(), first.ravel()))[0]
    return np.unravel_index(best, first.shape)


def main():
    p = argparse.ArgumentParser(
        description="Find a compromise slope and intercept.")
    p.add_argument("heatmaps", nargs="+", help="two or more heatmap.csv files")
    p.add_argument("--mode", choices=("worst", "mean"), default="worst")
    args = p.parse_args()

    if len(args.heatmaps) < 2:
        p.error("at least two heatmap files are required")

    try:
        loaded = [load_heatmap(path) for path in args.heatmaps]
    except (OSError, ValueError) as e:
        sys.exit(f"ERROR: {e}")

    slopes, intercepts, _ = loaded[0]
    for path, (s, i, _) in zip(args.heatmaps, loaded):
        if not (np.array_equal(s, slopes) and np.array_equal(i, intercepts)):
            sys.exit(f"ERROR: {path} has different axes. Create all heat maps "
                     "without --regression and with the same MAX_SLOPE.")

    maps = np.stack([m for _, _, m in loaded])
    row, col = find_compromise(maps, args.mode)

    print(f"Mode:      {args.mode}")
    print(f"Slope:     {slopes[col]:.8f}")
    print(f"Intercept: {intercepts[row]:.6f}")
    print()
    print(f"{'sMAPE':>7}  {'own best':>8}  {'loss':>6}  file")
    for path, m in zip(args.heatmaps, maps):
        print(f"{m[row, col]:7.2f}  {m.min():8.2f}  "
              f"{m[row, col] - m.min():+6.2f}  {path}")


if __name__ == "__main__":
    main()
