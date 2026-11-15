"""
Shared configuration for the yolov8s / rtdetr-l / Faster R-CNN benchmark.

Every hyperparameter that *can* be made identical across the three
frameworks lives here, and every script in this folder imports from it
instead of hardcoding its own copy -- that's what "same conditions"
means in practice: one number, used by all three trainers.

What can't be made literally identical: Ultralytics (YOLO/RT-DETR) and
torchvision's Faster R-CNN have fundamentally different training
recipes (optimizer, LR schedule, augmentation pipeline). Forcing those
internals to match byte-for-byte would mean reimplementing Ultralytics'
training loop from scratch, which is its own source of bugs and not
what "comparable" benchmarking normally means. Instead, everything
observable from the outside -- image size, epoch budget, batch size,
early-stopping patience, train/val/test split, confidence floor used
for mAP, the fixed confidence threshold used for the single-point
precision/recall numbers, and the random seed -- is pinned identically.
"""
from pathlib import Path

# ---- paths -----------------------------------------------------------------
BENCHMARK_ROOT = Path("/data/joniel/DOSS-D/datasets/mmos_benchmark")
RESULTS_ROOT = Path("/data/joniel/DOSS-D/mmos_benchmark/benchmark_results")

# Squash-resized (non-letterboxed) copy of BENCHMARK_ROOT -- see
# build_squashed_dataset.py. Built once, on demand, to match Faster
# R-CNN's preprocessing (plain resize to IMG_SIZE x IMG_SIZE, no
# aspect-ratio-preserving padding) for the YOLO/RT-DETR squash-resize
# ablation. Derived from BENCHMARK_ROOT rather than hardcoded so it
# resolves correctly wherever BENCHMARK_ROOT itself points.
BENCHMARK_ROOT_SQUASHED = BENCHMARK_ROOT.parent / "mmos_benchmark_squashed"

MODALITIES = ["screen", "thermal", "wide", "zoom"]
MODEL_NAMES = ["yolov8s", "rtdetr-l", "frcnn"]

NUM_CLASSES = 2          # classes {0, 1}, per mmos_benchmark/<modality>/data.yaml
CLASS_IDS = [0, 1]

# ---- shared training hyperparameters ---------------------------------------
IMG_SIZE = 640
EPOCHS = 200
BATCH_SIZE = 8
PATIENCE = 20             # early-stopping patience, in epochs with no val improvement
SEED = 42
WORKERS = 4

# ---- shared evaluation hyperparameters -------------------------------------
# Detections kept for mAP computation (needs the full confidence range to
# trace out the precision/recall curve -- do not raise this).
MAP_CONF_FLOOR = 0.001
# Fixed operating point used ONLY for the single-number precision/recall
# metrics, identical across all three models so those numbers are
# comparable (each framework's own "best F1 threshold" would not be).
PR_CONF_THRESHOLD = 0.25
# IoU at which a prediction counts as matching a ground-truth box for the
# precision/recall computation (mAP@50:95 itself sweeps its own IoU range
# internally via torchmetrics/COCO-style matching).
PR_IOU_THRESHOLD = 0.5

DEVICE = "0"  # single-GPU index as a string, passed to Ultralytics; frcnn_bench.py
              # resolves "cuda:0"/"cpu" itself from this same value.

# ---- SAHI (sliced inference) small-object experiment -----------------------
# Slice size matches IMG_SIZE deliberately -- this experiment's whole point is
# feeding the *same* trained wide/YOLOv8s model native-resolution 640x640
# crops instead of one downscaled 640x640 view of the full 1920x1080 frame.
SAHI_SLICE_OVERLAP_RATIO = 0.2
