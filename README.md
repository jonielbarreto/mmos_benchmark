# MMOS Benchmark (`mmos_benchmark`)

Benchmark comparing three object detectors — **YOLOv8s**, **RT-DETR-l**, and **Faster R-CNN
(ResNet-50 FPN)** — trained and evaluated under matched conditions on the
[MMOS dataset](https://huggingface.co/datasets/AuSSys/MMOS), across its four sensing
modalities (`screen`, `thermal`, `wide`, `zoom`). Includes two follow-up ablations: inference
with SAHI (sliced inference) for small-object detection, and a squash-resize preprocessing
comparison against Faster R-CNN's plain-resize pipeline.

---

## Repository structure

```text
mmos_benchmark/
├── bench_config.py             # Shared paths, hyperparameters and class/modality definitions
├── ultralytics_common.py       # Shared train/evaluate flow for the two Ultralytics models (YOLOv8s, RT-DETR-l)
├── yolo_test.py                 # YOLOv8s training + evaluation, one run per modality
├── rtdetr_test.py               # RT-DETR-l training + evaluation, one run per modality
├── frcnn_test.py                # Faster R-CNN (torchvision) training + evaluation, one run per modality
├── bench_eval.py                 # Model-agnostic evaluation shared by all three detectors (mAP + fixed-threshold precision/recall)
├── run_benchmark.py               # Orchestrates the full sweep: all modalities x all 3 models (+ summary report)
├── iou_match_eval.py               # Re-scores already-trained YOLOv8s/RT-DETR-l weights at NMS IoU=0.5 (matching Faster R-CNN's default)
├── build_squashed_dataset.py       # Builds a squash-resized (non-letterboxed) copy of the dataset
├── squash_resize_experiment.py     # Re-trains/evaluates YOLOv8s + RT-DETR-l with Faster R-CNN's plain-resize preprocessing
├── sahi_eval.py                     # Evaluates an already-trained YOLOv8s/wide model under SAHI sliced inference
├── yolo_inference.py                 # Standalone YOLO inference + COCO-eval helper for a single modality
├── visualize_detections.py            # Side-by-side ground-truth vs. detections plot for one test image
└── requirements.txt
```

---

## Method

Every script reads its hyperparameters from `bench_config.py` (image size, epochs, batch size,
early-stopping patience, confidence thresholds, IoU threshold, seed) so the three frameworks are
trained and scored under matched conditions wherever a parameter is externally comparable.
Where it isn't (optimizer, LR schedule, augmentation — each framework has its own training
recipe), that's called out in the corresponding script's docstring.

Evaluation (`bench_eval.py`) uses torchmetrics' COCO-style `MeanAveragePrecision` for mAP /
mAP50 and COCO's small/medium/large size breakdown, plus a fixed-threshold greedy IoU-matching
pass (`PR_CONF_THRESHOLD`, `PR_IOU_THRESHOLD` in `bench_config.py`) for single-number
precision/recall, computed identically across all three models.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Point `BENCHMARK_ROOT` in `bench_config.py` at your local copy of the
[MMOS dataset](https://huggingface.co/datasets/AuSSys/MMOS) (YOLO-format, one `data.yaml` per
modality), then:

```bash
# Sanity-check the whole pipeline end to end (1 epoch per run)
python run_benchmark.py --smoke-test

# Full sweep: 4 modalities x 3 models
python run_benchmark.py

# Evaluate already-trained weights without retraining
python run_benchmark.py --eval-only

# Ablations (run after the main sweep / after their own prerequisite script)
python build_squashed_dataset.py && python squash_resize_experiment.py
python sahi_eval.py
python iou_match_eval.py --modalities wide screen

# Qualitative inspection of one image
python visualize_detections.py --model yolov8s --modality wide --image seq02_0001234
```

Results are written to `benchmark_results/<modality>/<run_name>/{detections.json,metrics.txt}`,
with a combined `benchmark_results/summary.txt` after a full `run_benchmark.py` sweep.

> **Note:** the dataset, trained weights, and generated `benchmark_results/` are not included in
> this repository. See the [MMOS dataset card](https://huggingface.co/datasets/AuSSys/MMOS) for
> the data and its own README.
