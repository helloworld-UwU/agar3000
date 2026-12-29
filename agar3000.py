# -*- coding: utf-8 -*-
"""agar3000 command-line interface: arguments, checks, logging, mode selection."""
 
import argparse
import os
import sys
from datetime import datetime
 
from main.pipeline import PipelineConfig, run_pipeline
 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VERSION = "v0.2.5"
 
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
 
BANNER = (r"""
 █████╗   ██████╗  █████╗ ██████╗
██╔══██╗ ██╔════╝ ██╔══██╗██╔══██╗
███████║ ██║  ███╗███████║██████╔╝
██╔══██║ ██║   ██║██╔══██║██╔══██╗
██║  ██║ ╚██████╔╝██║  ██║██║  ██║
╚═╝  ╚═╝  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝
 
 ██████╗  ██████╗  ██████╗  ██████╗
 ╔═══██╝ ██╔═████╗██╔═████╗██╔═████╗
 █████╗  ██║██╔██║██║██╔██║██║██╔██║
 ╚═══██╗ ████╔╝██║████╔╝██║████╔╝██║
██████╔╝ ╚██████╔╝╚██████╔╝╚██████╔╝
╚═════╝   ╚═════╝  ╚═════╝  ╚═════╝
""")
 
 
# ----------------------------------------------------------------------
# Logging — tees stdout to output_folder/agar3000_<timestamp>.log
# ----------------------------------------------------------------------
 
class _Tee:
    """Writes to both the original stdout and a log file simultaneously."""
    def __init__(self, log_path):
        self._stdout = sys.stdout
        self._file = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = self
 
    def write(self, msg):
        self._stdout.write(msg)
        self._file.write(msg)
 
    def flush(self):
        self._stdout.flush()
        self._file.flush()
 
    def close(self):
        sys.stdout = self._stdout
        self._file.close()
 
    def __getattr__(self, name):
        return getattr(self._stdout, name)
 
 
def timestamp():
    """Current time in the form used in log messages."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def file_stamp():
    """Current time in a form that is safe for file and folder names."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logging(output_folder):
    log_name = f"agar3000_{file_stamp()}.log"
    log_path = os.path.join(output_folder, log_name)
    return _Tee(log_path), log_path
 
 
# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def fail(message, code=1):
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(code)
    
def find_images(input_path, recursive=False, exclude=None):
    """
    Returns the sorted images for a single file or a folder, together with
    the output folders that were skipped.

    With recursive=True all subfolders are searched, except hidden ones,
    the folder given in exclude and earlier agar3000 output folders.
    """
    def key(path):
        return os.path.normcase(os.path.realpath(path))

    skipped = []
    if os.path.isfile(input_path):
        candidates = [input_path]
    else:
        candidates = []
        for root, dirs, files in os.walk(input_path):
            if root != input_path and (
                    (exclude and key(root) == key(exclude))
                    or any(f.startswith("agar3000_") and f.endswith(".log")
                           for f in files)):
                skipped.append(root)
                dirs.clear()  # do not descend
                continue
            candidates.extend(os.path.join(root, f) for f in files
                              if not f.startswith("."))
            dirs[:] = ([d for d in dirs if not d.startswith(".")]
                       if recursive else [])
    images = sorted(p for p in candidates
                    if os.path.isfile(p)
                    and os.path.splitext(p)[1].lower() in EXTS)
    return images, skipped

def check_name_clashes(images):
    """Exits if images in one folder differ only in extension or letter case."""
    groups = {}
    for path in images:
        stem = os.path.splitext(path)[0]
        groups.setdefault(stem.lower(), []).append(path)
 
    clashes = [paths for paths in groups.values() if len(paths) > 1]
    if clashes:
        listing = "\n".join("  " + ", ".join(paths) for paths in clashes)
        fail("Images with the same name would overwrite each other's "
             f"results. Please rename them:\n{listing}")
 
def check_validation(path):
    """Exits unless path is a non-empty UTF-8 csv text file."""
    def bad(message):
        fail(f"--validation: {message}", code=2)
 
    if not os.path.isfile(path):
        bad(f"file not found: {path}")
    if not path.lower().endswith(".csv"):
        bad(f"expected a .csv file, got: {path}")
    try:
        with open(path, encoding="utf-8-sig") as f:
            content = f.read()
    except UnicodeDecodeError:
        bad(f"{path} is not a UTF-8 text file")
    except OSError as e:
        bad(f"cannot read {path} ({e})")
    if "\x00" in content:
        bad(f"{path} contains binary data")
    if not content.strip():
        bad(f"{path} is empty")
 
 
def parse_args():
    """
    Parse arguments, run sanity checks and set defaults
    """
    
    p = argparse.ArgumentParser(
        epilog=(
            "Try it with the demo data:\n"
            "  Surface illuminated plates:  python agar3000.py demo/epi demo/epi/results\n"
            "  Transilluminated plates:     python agar3000.py demo/tra demo/tra/results -t"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input_path", type=str,
                   help="path to the folder with plate images, or single image file")
    p.add_argument("output_path", type=str, help="path for results")
    p.add_argument("-t", action="store_true",
                   help="use if your plates are trans-illuminated")
    p.add_argument("-b", action="store_true",
                   help="faster inference at the cost of a slight loss of precision")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("-r", action="store_true", dest="recursive",
                      help="analyse the images in all subfolders too")
    p.add_argument("--extra", action="store_true",
                   help="get more of intermediate output (slow)")
    p.add_argument("--no-crop", action="store_true",
                   help="skip plate cropping (use for non-circular plates)")
    mode.add_argument("--validation", type=str, default=None, metavar="",
                      help="evaluate the results against ground-truth counts "
                           "in a CSV file (at least 2 images)")
 
    # Hidden options; None means "take the default for the chosen flags"
    for name, kind, default in (
            ("--model", str, None), 
            ("--rows", int, None),
            ("--cols", int, None), 
            ("--overlap", float, 0.1),
            ("--tol", int, 3), 
            ("--scale", int, 512),
            ("--score", float, None), 
            ("--margin", float, 1), 
            ("--slope", float, None),
            ("--intercept", float, None)):
        p.add_argument(name, type=kind, default=default, help=argparse.SUPPRESS)
 
    args = p.parse_args()
 
    
    # check input/output
    args.input_path = os.path.abspath(args.input_path)
    args.output_path = os.path.abspath(args.output_path)
    if args.input_path == args.output_path:
        args.output_path = os.path.join(args.output_path,
                                        f"agar3000_{file_stamp()}")
           
    if not os.path.exists(args.input_path):
        fail(f"Input path/file does not exist: {args.input_path}")
    
    
    # check images
    single = os.path.isfile(args.input_path)
    if single:
        args.recursive = False  # -r has no meaning for a single file
    
    args.images, args.skipped = find_images(args.input_path, recursive=args.recursive,
                                  exclude=args.output_path)
    
    single = os.path.isfile(args.input_path)
    supported = ", ".join(sorted(EXTS))
    if not args.images:
        what = ("Unsupported file type" if single
                else "No supported images found in folder")
        fail(f"{what}: {args.input_path}\n  Supported formats: {supported}")
    if args.validation is not None and len(args.images) < 2:
        fail(f"--validation requires at least 2 images (found {len(args.images)}).")
    check_name_clashes(args.images)
    

    # reconfigure for -b and -t flags combination
    # slope, intercept: threshold = slope * count + intercept
    defaults = {
        (False, False): {"slope": -0.002075, "intercept": 0.5875, "score": 0.325, "rows": 4, "cols": 4, "model": "model/frcnn_lr.onnx"},
        (False, True):  {"slope": -0.000425,        "intercept": 0.5125,     "score": 0.47, "rows": 4, "cols": 4, "model": "model/frcnn_hr.onnx"},
        (True, False):  {"slope": -0.002775, "intercept": 0.454167, "score": 0.20, "rows": 3, "cols": 3, "model": "model/frcnn_lr.onnx"},
        (True, True):   {"slope": -0.000475,        "intercept": 0.3875,     "score": 0.295, "rows": 3, "cols": 3, "model": "model/frcnn_hr.onnx"},
    }
    for key, value in defaults[(args.b, args.t)].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if (args.slope is None) != (args.intercept is None):
        fail("--slope and --intercept must be given together.")
 
    # Check and reconfigur for validation mode
    if args.validation is not None:
        args.validation = os.path.abspath(args.validation)
        check_validation(args.validation)
        args.score = 0.1
        args.slope = None
        args.intercept = None
 
    return args
 
 
def print_configuration(args, log_path):
    print(f"START: {timestamp()}")
    print("=====================================================")
    print(BANNER)
    print(f"{VERSION:>47}")
    print("=====================================================")
    print("Configurations:")
    print(f"  Input                   : {args.input_path}")
    print(f"  Output folder           : {args.output_path}")

    print(f"  Mode                    : {'Trans-illumination' if args.t else 'Epi-illumination'}")
    print(f"  Model                   : {args.model}")
    print(f"  Extra output            : {args.extra}")
    if args.no_crop:
        print(f"  No-crop mode            : {args.no_crop}")
    else:
        print("  --- Cropping ---")
        print(f"  Plate margin offset     : {args.margin}")
    print("  --- Tiling ---")
    print(f"  Grid                    : {args.rows} rows x {args.cols} cols")
    print(f"  Overlap                 : {args.overlap}")
    print(f"  Tolerance               : {args.tol}")
    print("  --- Detection ---")
    print(f"  Scale                   : {args.scale}")
    print(f"  Min. score filter       : {args.score}")
    regression = None
    if args.slope is not None:
        regression = (f"corrected_score = ({args.slope:.8f} * count) "
                      f"+ {args.intercept:.6f}")
    print(f"  Correction regression   : {regression}")
    if args.validation is not None:
        print("  --- Validation ---")
        print(f"  Validation mode         : {args.validation}")
    print("-----------------------------------------------------")
    print(f"Log: {log_path}")
    found = f"Found {len(args.images)} image{'s' if len(args.images) != 1 else ''}"
    if args.recursive:
        n = len({os.path.dirname(p) for p in args.images})
        found += f" in {n} folder{'s' if n != 1 else ''}"
    print(f"  {found}")
    for folder in args.skipped:
        print(f"  Skipped output folder   : {folder}")
    print("=====================================================")
 
 
def main():
    args = parse_args() 
    os.makedirs(args.output_path, exist_ok=True)
    tee, log_path = setup_logging(args.output_path)
 
    try:
        print_configuration(args, log_path)
 
        cfg = PipelineConfig(
            # Relative model paths are resolved against the script folder
            model=os.path.join(BASE_DIR, args.model),
            input_path=args.input_path,
            output_path=args.output_path,
            grid=(args.rows, args.cols),
            overlap=args.overlap,
            tol=args.tol,
            scale=args.scale,
            score=args.score,
            extra=args.extra,
            no_crop=args.no_crop,
            margin=args.margin,
            score_regression=(args.slope, args.intercept),
            validation=args.validation,
        )
 
        try:
            run_pipeline(args.images, cfg)
        except Exception as e:
            print(f"ERROR: {e}")
            raise
 
        print("-----------------------------------------------------")
        print(f"FINISH: {timestamp()}")
    finally:
        tee.close()
 
 
if __name__ == "__main__":
    main()