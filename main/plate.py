# -*- coding: utf-8 -*-
"""
Plate detection 

Finds plate on an image. Crop and mask image accordingly 
"""


import cv2
import numpy as np


# ----------------------------------------------------------------------
# FIND PLATE
# ----------------------------------------------------------------------


def find_circle_mask(img, margin=1, detect_size=256,
                     tolerance=0.10, min_support=0.5):
    """
    Constraints exploited:
      - Plate diameter >= 2/3 of the image short side
      - Plate is roughly centred (centre within 25% of short side)
      - Plate extends beyond the image by at most `tolerance` * radius
 
    Parameters
    ----------
    img         : uint8 grayscale or BGR image.
    margin      : Radius scale factor.
    detect_size : Short-side resolution for internal detection.
    tolerance   : Allowed overshoot beyond any border (0 <= tolerance < 1).
    min_support : Minimum fraction of the visible circumference on edges.
 
    Returns
    -------
    plate_mask : uint8 mask, 255 inside the circle, at original resolution.
    bbox       : (x1, y1, x2, y2), clipped to the image.
    """
    
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1).")
 
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
 
    scale = detect_size / min(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    short_side = min(sh, sw)
 
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(small)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 1)
    med = float(np.median(blurred))
    edges = cv2.Canny(blurred, 0.5 * med, min(255.0, 1.5 * med))
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
 
    r_min = int(short_side * 0.33)
    r_max = int(np.ceil(short_side * 0.5 / (1 - tolerance)))
 
    # Hough is used only to propose centres
    circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1.0,
                               minDist=short_side * 0.02, param1=200, param2=8,
                               minRadius=r_min, maxRadius=r_max)
    centres = set()
    if circles is not None:
        near = [(x, y) for x, y, _ in circles.reshape(-1, 3)
                if np.hypot(x - sw / 2, y - sh / 2) <= short_side * 0.25]
        offsets = range(-3, 4, 2) # !!!!!(-3, 4)!!!!!!
        centres = {(round(float(x)) + i, round(float(y)) + j)
                   for x, y in near[:10] for i in offsets for j in offsets}
 
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False) #!!!!!360!!!!!
    cos, sin = np.cos(angles), np.sin(angles)
    radii = np.arange(r_min, r_max + 1)
    
    candidates = []  # list of (x, y, r, support, eff_support)

    for x, y in sorted(centres):
        overshoot = np.maximum.reduce(
            [radii - x, radii - y, x + radii - sw, y + radii - sh, 0 * radii]
        ) / radii
        rr = radii[overshoot <= tolerance]
        if not rr.size:
            continue

        px = np.rint(x + rr[:, None] * cos).astype(int)
        py = np.rint(y + rr[:, None] * sin).astype(int)
        inside = (px >= 0) & (px < sw) & (py >= 0) & (py < sh)
        inside_cnt = inside.sum(1)

        hit = np.zeros(px.shape, bool)
        hit[inside] = edges[py[inside], px[inside]] > 0
        support = hit.sum(1) / np.maximum(inside_cnt, 1)

        # Penalize circles that push a large fraction of their circumference off-screen
        inside_frac = inside_cnt / len(angles)
        eff_support = support * np.sqrt(inside_frac)

        ok = np.flatnonzero(support >= min_support)
        if not ok.size:
            continue

        # Keep the outermost well-supported ring for this center
        ring = ok[rr[ok] >= rr[ok[-1]] - 3]
        i = ring[np.argmax(eff_support[ring])]
        candidates.append((x, y, int(rr[i]), float(support[i]), float(eff_support[i])))

    best = None
    if candidates:
        # Global filter: only allow candidates close to the highest observed eff_support,
        # then take the outermost among those
        max_eff = max(c[4] for c in candidates)
        strong = [c for c in candidates if c[4] >= 0.92 * max_eff]
        best = max(strong, key=lambda c: (c[2], c[4]))  # largest radius, then best support

    if best is not None:
        scx, scy, sr = best[:3]
    else:
        # Fallback: Otsu + largest contour (tolerance is not enforced here)
        _, binary = cv2.threshold(enhanced, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError("Circle detection failed (no contours found).")
        (scx, scy), sr = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
 
    cx, cy = int(scx / scale), int(scy / scale)
    r = int(sr / scale * margin)
    plate_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(plate_mask, (cx, cy), r, 255, -1)
    bbox = (max(cx - r, 0), max(cy - r, 0), min(cx + r, w), min(cy + r, h))
    
    
    return plate_mask, bbox



def apply_circular_mask(target_img, mask, bbox, apply_mask: bool = True):
    """
    Crop target_img to the bounding box; return (cropped_img, cropped_mask).

    apply_mask=True  : set pixels outside the circle to black.
    apply_mask=False : crop only.
    """
    x1, y1, x2, y2 = bbox

    cropped_img = target_img[y1:y2, x1:x2]
    cropped_mask = mask[y1:y2, x1:x2] if mask is not None else None

    if apply_mask and cropped_mask is not None:
        cropped_img = cv2.bitwise_and(cropped_img, cropped_img,
                                      mask=cropped_mask)

    return cropped_img, cropped_mask

# ----------------------------------------------------------------------
# PROCESS IMAGE (PIPELINE)
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# process_plate
# ----------------------------------------------------------------------

def process_plate(image, margin=None, detect_size=256):
    """
    Normalise illumination, detect the petri-dish circle, and crop to it.

    Parameters
    ----------
    image          : uint8 BGR image (e.g. plate.image).
    gradient_power : int   Polynomial order for background correction.
    margin         : float Radius scale factor (default: MARGIN).
    detect_size    : int   Short-side resolution for circle detection.

    Returns
    -------
    cropped   : uint8 BGR image cropped to the plate bounding box.
    crop_bbox : (x1, y1, x2, y2) in original image coordinates.
    """
    if image is None:
        raise ValueError("No image provided.")

    if margin is None:
        margin = MARGIN




    # -- Detect circle and crop -------------------------------------------
    plate_mask, crop_bbox = find_circle_mask(
        image,
        margin=margin,
        detect_size=detect_size,
    )

    cropped, _ = apply_circular_mask(image, plate_mask, crop_bbox)

    # -- Free full-resolution intermediates -------------------------------
    del plate_mask
    return cropped, crop_bbox