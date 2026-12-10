"""Qualitative inspection of one test image.

Shows the ground truth next to the model's detections at conf >= 0.5, with
matching at IoU >= 0.5 (greedy, same class, same convention as bench_eval):

  Ground truth panel : GT boxes colored by class; missed GT (FN) in yellow dashed.
  Detection panel    : TP boxes colored by class (solid); FP in magenta dashed.

The predicting weights, preprocessing and NMS IoU are the same ones used
for the reported metrics, so the boxes shown are the boxes that were scored.

Examples:
    python visualize_detections.py --model yolov8s --modality wide --image seq02_0001234
    python visualize_detections.py --model frcnn --modality screen --image 0001234 --show
    python visualize_detections.py --model rtdetr-l --modality thermal --image 0000100 --squashed
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

import bench_config as cfg
import bench_eval
import ultralytics_common as uc

CLASS_COLORS = {0: "#00e676", 1: "#2979ff"}
FP_COLOR = "#ff1744"
FN_COLOR = "#ffea00"


def run_name_for(model: str, modality: str, squashed: bool) -> str:
    return f"{model}_squash_{modality}" if squashed else f"{model}_{modality}"


def predict_ultralytics(model: str, modality: str, image_path: Path, squashed: bool, nms_iou: float):
    from ultralytics import RTDETR, YOLO

    model_cls = YOLO if model == "yolov8s" else RTDETR
    weights = uc.weights_path(run_name_for(model, modality, squashed))
    if not weights.exists():
        raise FileNotFoundError(f"no trained weights at {weights}")
    trained = model_cls(str(weights))
    device = cfg.DEVICE if torch.cuda.is_available() else "cpu"

    if squashed:
        src = cfg.BENCHMARK_ROOT_SQUASHED / modality / "test" / "images" / image_path.name
    else:
        src = image_path

    res = trained.predict(source=str(src), imgsz=cfg.IMG_SIZE, conf=cfg.MAP_CONF_FLOOR,
                          iou=nms_iou, device=device, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().clone()
    scores = res.boxes.conf.cpu()
    labels = res.boxes.cls.cpu().long()

    if squashed:
        with Image.open(image_path) as im:
            native_w, native_h = im.size
        boxes[:, [0, 2]] *= native_w / cfg.IMG_SIZE
        boxes[:, [1, 3]] *= native_h / cfg.IMG_SIZE
    return boxes, scores, labels


def predict_frcnn(modality: str, image_path: Path, nms_iou: float):
    import frcnn_test as ft

    model, device = ft.load_trained_model(modality)
    model.eval()
    model.roi_heads.score_thresh = cfg.MAP_CONF_FLOOR
    model.roi_heads.nms_thresh = nms_iou
    model.roi_heads.detections_per_img = 300

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        native_w, native_h = im.size
        resized = im.resize((cfg.IMG_SIZE, cfg.IMG_SIZE))
    tensor = TF.to_tensor(resized).to(device)

    with torch.no_grad():
        out = model([tensor])[0]

    boxes = out["boxes"].cpu().clone()
    boxes[:, [0, 2]] *= native_w / cfg.IMG_SIZE
    boxes[:, [1, 3]] *= native_h / cfg.IMG_SIZE
    labels = out["labels"].cpu() - 1  # undo the +1 background offset
    return boxes, out["scores"].cpu(), labels


def load_gt(label_path: Path, native_w: int, native_h: int):
    boxes, labels = [], []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, xyxy = bench_eval._yolo_line_to_xyxy(parts, native_w, native_h)
            labels.append(cls)
            boxes.append(xyxy)
    boxes_np = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    labels_np = np.array(labels, dtype=np.int64)
    return boxes_np, labels_np


def match(gt_boxes, gt_labels, det_boxes, det_scores, det_labels, conf: float, iou: float):
    det_boxes = det_boxes.numpy()
    det_scores = det_scores.numpy()
    det_labels = det_labels.numpy()

    keep = det_scores >= conf
    det_boxes, det_scores, det_labels = det_boxes[keep], det_scores[keep], det_labels[keep]

    is_tp = np.zeros(len(det_boxes), dtype=bool)
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    for i in np.argsort(-det_scores):
        candidates = np.where((gt_labels == det_labels[i]) & ~gt_matched)[0]
        if len(candidates) == 0:
            continue
        ious = bench_eval._box_iou(det_boxes[i:i + 1], gt_boxes[candidates])[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou:
            is_tp[i] = True
            gt_matched[candidates[j]] = True

    return det_boxes, det_scores, det_labels, is_tp, gt_matched


def draw_box(ax, box, color, linestyle="-", linewidth=2.0, label=None):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                           edgecolor=color, linewidth=linewidth, linestyle=linestyle))
    if label:
        ax.text(x1, max(y1 - 2, 0), label, color=color, fontsize=7,
                bbox=dict(facecolor="black", alpha=0.4, pad=1, linewidth=0))


def make_figure(image_path: Path, gt_boxes, gt_labels, det, out_path: Path, title: str, show: bool):
    det_boxes, det_scores, det_labels, is_tp, gt_matched = det
    img = np.asarray(Image.open(image_path).convert("RGB"))

    fig, (ax_gt, ax_det) = plt.subplots(1, 2, figsize=(16, 7))
    for ax in (ax_gt, ax_det):
        ax.imshow(img)
        ax.axis("off")

    ax_gt.set_title(f"Ground truth ({len(gt_boxes)} objects)")
    for box, label in zip(gt_boxes, gt_labels):
        draw_box(ax_gt, box, CLASS_COLORS.get(int(label), "white"))
    for box, label, matched in zip(gt_boxes, gt_labels, gt_matched):
        if not matched:
            draw_box(ax_gt, box, FN_COLOR, linestyle="--", linewidth=2.5)

    n_tp, n_fp = int(is_tp.sum()), int((~is_tp).sum())
    ax_det.set_title(f"Detections conf>=0.5 ({n_tp} TP, {n_fp} FP)")
    for box, score, label, tp in zip(det_boxes, det_scores, det_labels, is_tp):
        if tp:
            draw_box(ax_det, box, CLASS_COLORS.get(int(label), "white"), label=f"{score:.2f}")
        else:
            draw_box(ax_det, box, FP_COLOR, linestyle="--", label=f"{score:.2f}")

    legend = [
        Line2D([0], [0], color=CLASS_COLORS[0], lw=2, label="class 0 (TP)"),
        Line2D([0], [0], color=CLASS_COLORS[1], lw=2, label="class 1 (TP)"),
        Line2D([0], [0], color=FP_COLOR, lw=2, ls="--", label="false positive"),
        Line2D([0], [0], color=FN_COLOR, lw=2, ls="--", label="missed GT (FN)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"figure saved to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=cfg.MODEL_NAMES)
    parser.add_argument("--modality", required=True, choices=cfg.MODALITIES)
    parser.add_argument("--image", required=True,
                        help="test image name, with or without .jpg (e.g. seq02_0001234)")
    parser.add_argument("--squashed", action="store_true",
                        help="use the squash-resize experiment weights for yolov8s/rtdetr-l")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU for both NMS and TP/FP matching")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    stem = Path(args.image).stem
    images_dir = cfg.BENCHMARK_ROOT / args.modality / "test" / "images"
    labels_dir = cfg.BENCHMARK_ROOT / args.modality / "test" / "labels"
    image_path = images_dir / f"{stem}.jpg"
    if not image_path.exists():
        raise FileNotFoundError(f"{image_path} not found in the test set")

    with Image.open(image_path) as im:
        native_w, native_h = im.size
    gt_boxes, gt_labels = load_gt(labels_dir / f"{stem}.txt", native_w, native_h)

    if args.model == "frcnn":
        det_boxes, det_scores, det_labels = predict_frcnn(args.modality, image_path, args.iou)
    else:
        det_boxes, det_scores, det_labels = predict_ultralytics(
            args.model, args.modality, image_path, args.squashed, args.iou)

    det = match(gt_boxes, gt_labels, det_boxes, det_scores, det_labels, args.conf, args.iou)
    det_boxes_k, det_scores_k, det_labels_k, is_tp, gt_matched = det

    print(f"\n{args.model} / {args.modality} / {stem}  (conf>={args.conf}, IoU>={args.iou})")
    for c in cfg.CLASS_IDS:
        tp = int((is_tp & (det_labels_k == c)).sum())
        fp = int((~is_tp & (det_labels_k == c)).sum())
        fn = int((~gt_matched & (gt_labels == c)).sum())
        print(f"  class {c}: TP={tp}  FP={fp}  FN={fn}")

    suffix = "_squashed" if args.squashed else ""
    out_path = args.out or (cfg.RESULTS_ROOT / "visualizations" /
                            f"{args.model}_{args.modality}{suffix}_{stem}.png")
    title = f"{args.model} / {args.modality}{' (squashed)' if args.squashed else ''} / {stem}"
    make_figure(image_path, gt_boxes, gt_labels, det, out_path, title, args.show)


if __name__ == "__main__":
    main()
