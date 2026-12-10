"""
Shared, model-agnostic evaluation used by yolo_bench.py, rtdetr_bench.py
and frcnn_bench.py, so the three frameworks are scored with the exact
same code rather than each framework's own (differently-defined)
metrics. Ground truth and detections are both expressed in each
image's native pixel resolution (not the 640x640 network-input size),
so "small/medium/large" means the same physical thing for every
modality and every model.

mAP numbers come from torchmetrics' MeanAveragePrecision (COCO-style
matching, COCO's own small/medium/large area thresholds). Precision
and recall are NOT something torchmetrics reports as single scalars --
COCO/torchmetrics evaluate a whole precision/recall curve, not one
operating point -- so those are computed here directly via greedy
IoU>=0.5 matching at one fixed confidence threshold (bench_config.
PR_CONF_THRESHOLD), applied identically to all three models. Without
that fix, "precision" for one model could silently mean "precision at
its own best-F1 threshold" and for another "precision at conf=0.5",
which would not be comparable at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchmetrics.detection.mean_ap import MeanAveragePrecision

import bench_config as cfg


# ----------------------------------------------------------------------------
# Ground truth loading (model-independent)
# ----------------------------------------------------------------------------

def _yolo_line_to_xyxy(parts: list[str], img_w: int, img_h: int) -> tuple[int, list[float]]:
    cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
    xmin = (cx - bw / 2) * img_w
    ymin = (cy - bh / 2) * img_h
    xmax = (cx + bw / 2) * img_w
    ymax = (cy + bh / 2) * img_h
    return cls, [xmin, ymin, xmax, ymax]


def load_ground_truth(images_dir: Path, labels_dir: Path) -> dict[str, dict]:
    """stem -> {"boxes": FloatTensor[N,4] xyxy, "labels": LongTensor[N],
    "width": int, "height": int} in the image's own native resolution."""
    ground_truth = {}
    for img_path in sorted(images_dir.glob("*.jpg")):
        stem = img_path.stem
        with Image.open(img_path) as im:
            w, h = im.size

        label_path = labels_dir / f"{stem}.txt"
        boxes, labels = [], []
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, xyxy = _yolo_line_to_xyxy(parts, w, h)
                boxes.append(xyxy)
                labels.append(cls)

        ground_truth[stem] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "width": w,
            "height": h,
        }
    return ground_truth


# ----------------------------------------------------------------------------
# mAP (torchmetrics, COCO-style area thresholds) -- same code path for all
# three models since all three hand this function the same kind of
# dict[str, {"boxes","scores","labels"}] in native-resolution pixels.
# ----------------------------------------------------------------------------

def _to_list(ground_truth: dict, detections: dict) -> tuple[list[dict], list[dict]]:
    """Aligns ground_truth and detections by key so torchmetrics sees
    matching per-image lists (including images with zero GT and/or zero
    detections, which must still be present for correct precision/recall
    curve accounting)."""
    preds, targets = [], []
    for stem, gt in ground_truth.items():
        det = detections.get(stem)
        if det is None:
            det = {"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.int64)}
        preds.append({
            "boxes": det["boxes"].float(),
            "scores": det["scores"].float(),
            "labels": det["labels"].long(),
        })
        targets.append({
            "boxes": gt["boxes"].float(),
            "labels": gt["labels"].long(),
        })
    return preds, targets


def _extract_per_class(results: dict, per_class_key: str) -> dict[int, float]:
    """torchmetrics only returns entries for classes actually present in
    the targets fed to it; anything else defaults to NaN here rather
    than being silently omitted from the report."""
    out = {c: float("nan") for c in cfg.CLASS_IDS}
    classes = results.get("classes")
    values = results.get(per_class_key)
    if classes is None or values is None:
        return out
    classes = classes.tolist() if torch.is_tensor(classes) else list(classes)
    values = values.tolist() if torch.is_tensor(values) else list(values)
    for c, v in zip(classes, values):
        if c in out:
            out[c] = float(v)
    return out


def compute_map_metrics(ground_truth: dict, detections: dict) -> dict:
    preds, targets = _to_list(ground_truth, detections)

    metric_5095 = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    metric_5095.update(preds, targets)
    r5095 = metric_5095.compute()

    metric_50 = MeanAveragePrecision(iou_type="bbox", class_metrics=True, iou_thresholds=[0.5])
    metric_50.update(preds, targets)
    r50 = metric_50.compute()

    per_class_5095 = _extract_per_class(r5095, "map_per_class")
    per_class_50 = _extract_per_class(r50, "map_per_class")

    def f(x):
        v = float(x)
        return None if v < 0 else v  # torchmetrics uses -1 for "undefined" (no instances of that class/size)

    return {
        "map50": {
            "overall": f(r50["map"]),
            "class_0": f(per_class_50.get(0, float("nan"))),
            "class_1": f(per_class_50.get(1, float("nan"))),
        },
        "map5095": {
            "overall": f(r5095["map"]),
            "class_0": f(per_class_5095.get(0, float("nan"))),
            "class_1": f(per_class_5095.get(1, float("nan"))),
            "small": f(r5095["map_small"]),
            "medium": f(r5095["map_medium"]),
            "large": f(r5095["map_large"]),
        },
    }


# ----------------------------------------------------------------------------
# Precision / recall at a single fixed operating point (NOT from
# torchmetrics -- see module docstring for why).
# ----------------------------------------------------------------------------

def _box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """boxes: [N,4] xyxy -> IoU matrix [N,M]."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_precision_recall(
    ground_truth: dict, detections: dict,
    conf_threshold: float = cfg.PR_CONF_THRESHOLD,
    iou_threshold: float = cfg.PR_IOU_THRESHOLD,
) -> dict:
    tp = {c: 0 for c in cfg.CLASS_IDS}
    fp = {c: 0 for c in cfg.CLASS_IDS}
    fn = {c: 0 for c in cfg.CLASS_IDS}

    for stem, gt in ground_truth.items():
        det = detections.get(stem, {"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.int64)})
        gt_boxes_np = gt["boxes"].numpy()
        gt_labels_np = gt["labels"].numpy()
        det_boxes_np = det["boxes"].numpy()
        det_scores_np = det["scores"].numpy()
        det_labels_np = det["labels"].numpy()

        keep = det_scores_np >= conf_threshold
        det_boxes_np, det_scores_np, det_labels_np = det_boxes_np[keep], det_scores_np[keep], det_labels_np[keep]

        for c in cfg.CLASS_IDS:
            gt_c = gt_boxes_np[gt_labels_np == c]
            det_mask_c = det_labels_np == c
            det_c_boxes = det_boxes_np[det_mask_c]
            det_c_scores = det_scores_np[det_mask_c]

            order = np.argsort(-det_c_scores)
            matched = np.zeros(len(gt_c), dtype=bool)
            ious = _box_iou(det_c_boxes, gt_c)

            for i in order:
                if len(gt_c) == 0:
                    fp[c] += 1
                    continue
                row = ious[i].copy()
                row[matched] = -1
                j = int(np.argmax(row))
                if row[j] >= iou_threshold:
                    matched[j] = True
                    tp[c] += 1
                else:
                    fp[c] += 1
            fn[c] += int((~matched).sum())

    def prec_rec(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        r = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0.0
        return p, r

    p0, r0 = prec_rec(tp[0], fp[0], fn[0])
    p1, r1 = prec_rec(tp[1], fp[1], fn[1])
    tp_all, fp_all, fn_all = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p_all, r_all = prec_rec(tp_all, fp_all, fn_all)

    return {
        "precision": {"overall": p_all, "class_0": p0, "class_1": p1},
        "recall": {"overall": r_all, "class_0": r0, "class_1": r1},
    }


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def save_detections_json(detections: dict, path: Path) -> None:
    """COCO-prediction-style records, one list entry per detected box.
    image_id is the frame's filename stem (not a pycocotools-style int)
    since this file is for human/traceable inspection, not re-feeding
    into pycocotools."""
    records = []
    for stem, det in detections.items():
        boxes = det["boxes"].tolist()
        scores = det["scores"].tolist()
        labels = det["labels"].tolist()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            records.append({
                "image_id": stem,
                "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO format: [x, y, w, h]
                "score": float(score),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(records, f)


def write_metrics_txt(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("mAP@50\n")
        f.write(f"  overall : {metrics['map50']['overall']}\n")
        f.write(f"  class_0 : {metrics['map50']['class_0']}\n")
        f.write(f"  class_1 : {metrics['map50']['class_1']}\n")
        f.write("\nmAP@50:95\n")
        f.write(f"  overall : {metrics['map5095']['overall']}\n")
        f.write(f"  class_0 : {metrics['map5095']['class_0']}\n")
        f.write(f"  class_1 : {metrics['map5095']['class_1']}\n")
        f.write(f"  small   : {metrics['map5095']['small']}\n")
        f.write(f"  medium  : {metrics['map5095']['medium']}\n")
        f.write(f"  large   : {metrics['map5095']['large']}\n")
        f.write("\nprecision\n")
        f.write(f"  overall : {metrics['precision']['overall']}\n")
        f.write(f"  class_0 : {metrics['precision']['class_0']}\n")
        f.write(f"  class_1 : {metrics['precision']['class_1']}\n")
        f.write("\nrecall\n")
        f.write(f"  overall : {metrics['recall']['overall']}\n")
        f.write(f"  class_0 : {metrics['recall']['class_0']}\n")
        f.write(f"  class_1 : {metrics['recall']['class_1']}\n")


def evaluate_and_save(ground_truth: dict, detections: dict, out_dir: Path) -> dict:
    """Runs both metric computations, writes detections.json and
    metrics.txt under out_dir, and returns the combined metrics dict."""
    metrics = compute_map_metrics(ground_truth, detections)
    metrics.update(compute_precision_recall(ground_truth, detections))

    save_detections_json(detections, out_dir / "detections.json")
    write_metrics_txt(metrics, out_dir / "metrics.txt")
    return metrics
