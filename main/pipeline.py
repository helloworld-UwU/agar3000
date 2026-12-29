# -*- coding: utf-8 -*-
"""Per-plate processing, the batch run and validation mode."""

import csv
import gc
import os
import posixpath
import shutil
from dataclasses import dataclass
from datetime import datetime

import cv2

import benchmark.validation as val
from benchmark.validation_report import build_report
import main.render as render
import main.tiling as tiling
from main.data import Plate
from main.dedup import resolve_duplicates
from main.detect_frcnn_onnx import detect_on_tiles, load_model
from main.filtering import filter_by_score
from main.plate import process_plate



@dataclass(frozen=True)
class PipelineConfig:
    model: str
    input_path: str   # image folder or single image file
    output_path: str
    grid: tuple = (4, 4)
    overlap: float = 0.1
    tol: int = 3
    scale: int = 512
    score: float = None
    extra: bool = False
    no_crop: bool = False
    margin: float = 1
    score_regression: tuple = None
    validation: str = None  # ground-truth CSV; set only in validation mode


def timestamp():
    """Current time in the form used in log messages."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def relative_dir(img_path, input_path):
    """Folder of the image relative to the input folder ("" if directly in it)."""
    root = (input_path if os.path.isdir(input_path)
            else os.path.dirname(input_path))
    rel = os.path.relpath(os.path.dirname(img_path), root)
    return "" if rel == os.curdir else rel.replace(os.sep, "/")


def run_plate(img_path, rcnn, cfg):
    """Processes one image. Returns (name, count), or None if unreadable.

    name is the sample id, preceded by its relative folder in recursive mode.
    """
    rel_dir = relative_dir(img_path, cfg.input_path)
    print("-----------------------------------------------------")
    print("-----------------------------------------------------")
    print(f"PROCESSING: {posixpath.join(rel_dir, os.path.basename(img_path))} "
          f"({timestamp()})")
    print("-----------------------------------------------------")

    # (1) Loading
    image = cv2.imread(img_path)
    if image is None:
        print(f"ERROR: Could not load image at {img_path}")
        return None

    sample_id = os.path.splitext(os.path.basename(img_path))[0]
    name = posixpath.join(rel_dir, sample_id)  # for messages and results
    extra_path = os.path.join(cfg.output_path, "extra", rel_dir, sample_id)
    plate = Plate(sample_id=sample_id, image_path=img_path, image=image,
                  rel_dir=rel_dir)

    # (2) Plate detection
    if cfg.no_crop:
        plate.cropped = plate.image
    else:
        plate.cropped, plate.crop_bbox = process_plate(plate.image,
                                                       margin=cfg.margin)

    # (3) Tiling
    tiling.make_tiles(plate, grid=cfg.grid, overlap=cfg.overlap)
    if cfg.extra:
        render.save_geometry(plate, extra_path,
                             name=f"1_{sample_id}_geometry")

    # (4) Colony detection
    print(f"Detection started:  {name} ({timestamp()})")
    detect_on_tiles(plate.tiles, rcnn, size=cfg.scale, conf=0.1,
                    normalize=True, rgb=True)
    if cfg.extra:
        render.show_tiles(plate, extra_path, name=f"2_{sample_id}_duplicated")
        render.save_csv(plate, extra_path, name=f"2_{sample_id}_duplicated")
    print(f"Detection finished: {name} ({timestamp()})")
    print("-----------------------------------------------------")

    # (5) Deduplication
    print(f"Deduplication started:  {name} ({timestamp()})")
    resolve_duplicates(plate.tiles, tol=cfg.tol)
    if cfg.extra:
        render.show_tiles(plate, extra_path,
                          name=f"3_{sample_id}_deduplicated")
        render.save_csv(plate, extra_path, name=f"3_{sample_id}_deduplicated")
        render.show_colonies(plate, extra_path, name=f"4_{sample_id}_joined")
    print(f"Deduplication finished: {name} ({timestamp()})")
    print("-----------------------------------------------------")

    # (6) Filtering and saving
    filter_by_score(plate.tiles, threshold=cfg.score,
                    score_regression=cfg.score_regression)
    render.save_json(plate, os.path.join(cfg.output_path, "predictions_json",
                                         rel_dir))
    # In validation mode val.render_json draws predictions/ later
    if cfg.validation is None:
        render.show_colonies(plate, os.path.join(cfg.output_path, "predictions",
                                                 rel_dir))

    return name, plate.count


def run_batch(img_paths, cfg,
              sum_name="SUM.csv", json_name="prediction.json"):
    """Processes all images, writing the summary CSV and the merged JSON."""
    rcnn = load_model(cfg.model)
    os.makedirs(cfg.output_path, exist_ok=True)
    counts = []
    # Number of var columns in the summary: the depth of the deepest image
    depth = max((len(relative_dir(p, cfg.input_path).split("/"))
                 for p in img_paths if relative_dir(p, cfg.input_path)),
                default=0)

    with open(os.path.join(cfg.output_path, sum_name), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([f"var{i}" for i in range(1, depth + 1)]
                        + ["Plate", "Colonies"])
        f.flush()

        for img_path in img_paths:
            result = run_plate(img_path, rcnn, cfg)
            if result is None:
                continue
            counts.append(result)

            # Written plate by plate so that partial results survive a crash
            name, n = result
            *folders, plate_name = name.split("/") if depth else [name]
            writer.writerow(folders + ["None"] * (depth - len(folders))
                            + [plate_name, n])
            f.flush()
            os.fsync(f.fileno())
            print(f"Results saved: {result[0]} ({timestamp()})")
            gc.collect()

    json_dir = os.path.join(cfg.output_path, "predictions_json")
    render.merge_json(json_dir, os.path.join(cfg.output_path, json_name))
    shutil.rmtree(json_dir)

    return counts

def run_validation(img_paths, cfg):
    """Returns the filtered counts and the path of the new summary CSV."""
    final_json = "raw_predictions.json"
    counts = run_batch(img_paths, cfg,
                       sum_name="raw_sum.csv", json_name=final_json)

    print(f"Validation started ({timestamp()})")
    print("-----------------------------------------------------")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    MIN_COUNT, MAX_COUNT = 11, 300  # inclusive ground-truth limits
    PRED = os.path.join(cfg.output_path, final_json)
    TRUTH = cfg.validation
    FILTERED_PRED = os.path.join(cfg.output_path, "predictions.json")
    SMAPE_CSV = os.path.join(cfg.output_path, "smape.csv")
    REPORT_TEMPLATE = os.path.join(base_dir, "benchmark","report_template.html")
    REPORT = os.path.join(cfg.output_path, "report.html")
    NEW_SUMMARY = os.path.join(cfg.output_path, "SUM.csv")

    images_folder = os.path.dirname(img_paths[0])

    ev = val.evaluate_thresholds(PRED, TRUTH,
                                 start=0.1, stop=0.95, step=0.005,
                                 min=MIN_COUNT, max=MAX_COUNT,
                                 csv_path=SMAPE_CSV)

    build_report(ev, REPORT, min=MIN_COUNT, max=MAX_COUNT,
                 n_outliers=5, template_path=REPORT_TEMPLATE)

    val.filter_json(PRED, FILTERED_PRED, ev["ids"])

    val.render_json(json_path=FILTERED_PRED,
                    images_folder=images_folder,
                    output_folder=os.path.join(cfg.output_path, "predictions"))

    # Names in ev are upper case; restore the original sample names
    original = {name.upper(): name for name, _ in counts}
    counts = [(original.get(name, name), int(n))
              for name, n in sorted(ev["pred"].items())]

    val.save_csv(counts=dict(counts), path=NEW_SUMMARY,
                 id_header="Plate", count_header="Colonies")

    return counts, NEW_SUMMARY

def print_summary(counts, sum_path):
    rows = [["Plate", "Colonies"]] + [[p, str(n)] for p, n in counts]
    widths = [max(len(row[i]) for row in rows) for i in range(2)]

    print("RESULTS:" if len(counts) <= 10 else "First 10 plates:")
    for row in rows[:11]:
        print("  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(row)))
    print(f"Summary saved to: {sum_path}")
    
def run_pipeline(img_paths, cfg):
    """Runs validation if cfg.validation is set, otherwise a plain batch run."""
    if cfg.validation is not None:
        counts, sum_path = run_validation(img_paths, cfg)
    else:
        counts = run_batch(img_paths, cfg)
        sum_path = os.path.join(cfg.output_path, "SUM.csv")
    print_summary(counts, sum_path)