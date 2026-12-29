# -*- coding: utf-8 -*-
"""
Score filtering.

The detector is run with a permissive confidence threshold so that faint
colonies survive into the tile dicts; the final cut is made here.

Optionally the threshold is adapted to colony density with a straight line:
threshold = slope * count + intercept, where count is the number of
detections that pass the base threshold.

Operates in-place on the {(row, col): Tile} dict held by Plate.tiles.
"""

# ----------------------------------------------------------------------
# FILTERING
# ----------------------------------------------------------------------

def filter_by_score(tiles, threshold, score_regression=None, verbose=False):
    """
    Drop colonies scoring below the threshold, in-place.

    With score_regression set, the cut is made twice: a first pass counts
    the survivors of the base threshold, that count fixes the corrected
    threshold, and the corrected threshold is then applied to the original
    detections — not to the first pass's output.

    Parameters
    ----------
    tiles            : dict {(row, col): Tile}
    threshold        : float, base confidence cut
    score_regression : (slope, intercept), or None to disable
    verbose          : print the derived line and count

    Returns
    -------
    threshold : float, the cut actually applied
    """
    thr = float(threshold)

    if not score_regression or None in score_regression:
        for t in tiles.values():
            t.colonies = [c for c in t.colonies if c.score >= thr]
        return thr

    # -- first pass: count only, leave tiles untouched ---------------------
    count = sum(sum(1 for c in t.colonies if c.score >= thr)
                for t in tiles.values())

    # -- derive the corrected threshold from that count --------------------
    slope, intercept = score_regression
    corrected = min(1.0, max(0.0, slope * count + intercept))

    if verbose:
        print(f"[score_regression] base={thr:.4f}, "
              f"slope={slope:.8f}, intercept={intercept:.6f}\n"
              f"                   count={count}, corrected={corrected:.4f}")

    # -- second pass: apply the corrected threshold to the originals -------
    for t in tiles.values():
        t.colonies = [c for c in t.colonies if c.score >= corrected]

    return corrected