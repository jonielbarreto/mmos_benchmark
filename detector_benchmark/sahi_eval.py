"""Small-object detection experiment: evaluate the already-trained
yolov8s/wide model under SAHI (Slicing Aided Hyper Inference) instead
of the main benchmark's single 640x640 resize.

No training happens here -- this loads the exact same weights
yolo_test.py produced for the "wide" modality and only changes how
inference is done: each native-resolution (1920x1080) test image is
cut into overlapping 640x640 slices, each slice is run through the
unmodified detector, and the per-slice detections are merged back into
full-image predictions (handled by the `sahi` package itself, not
reimplemented here, since it is the cited method and its merge/NMS
logic is the part that would be easy to get subtly wrong by hand).

Ground truth and the confidence/IoU conventions (MAP_CONF_FLOOR for the
full detection set, PR_CONF_THRESHOLD/PR_IOU_THRESHOLD for the single
precision/recall operating point) are the exact same ones bench_eval.py
uses for the main benchmark, so these numbers are directly comparable
to the plain yolov8s/wide row in benchmark_results/summary.txt -- that
comparison is the entire point of this experiment.

Requires the `sahi` package (`pip install sahi`).
"""
from pathlib import Path

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import torch

import bench_config as cfg
import bench_eval
import ultralytics_common as uc


def load_sahi_model(weights_path: Path) -> AutoDetectionModel:
    device = f"cuda:{cfg.DEVICE}" if torch.cuda.is_available() else "cpu"
    # "ultralytics" is SAHI's current generic type for any Ultralytics-trained
    # model (YOLOv8/v9/v10/v11, RT-DETR, ...); older sahi releases only know
    # this model as "yolov8" -- if from_pretrained rejects "ultralytics" as an
    # unregistered model_type, switch this string to "yolov8" for your
    # installed sahi version.
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights_path),
        confidence_threshold=cfg.MAP_CONF_FLOOR,  # keep the full detection set for the mAP curve
        device=device,
    )


def collect_sahi_detections(detection_model: AutoDetectionModel, images_dir: Path) -> dict[str, dict]:
    detections: dict[str, dict] = {}
    image_paths = sorted(images_dir.glob("*.jpg"))

    for i, img_path in enumerate(image_paths):
        result = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=cfg.IMG_SIZE,
            slice_width=cfg.IMG_SIZE,
            overlap_height_ratio=cfg.SAHI_SLICE_OVERLAP_RATIO,
            overlap_width_ratio=cfg.SAHI_SLICE_OVERLAP_RATIO,
            # Explicit, not sahi's default (GREEDYNMM/IOS): at
            # confidence_threshold=MAP_CONF_FLOOR (0.001, kept low so the
            # full detection set survives for the mAP curve) sahi silently
            # overrides to NMS/IOU anyway -- stating it here makes that
            # merge behavior reproducible instead of an implicit,
            # version-dependent auto-switch, and ties it to the same 0.5
            # IoU already used for precision/recall elsewhere.
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=cfg.PR_IOU_THRESHOLD,
            verbose=0,
        )

        boxes, scores, labels = [], [], []
        for pred in result.object_prediction_list:
            x1, y1, x2, y2 = pred.bbox.to_xyxy()  # already in native-image pixel coordinates
            boxes.append([x1, y1, x2, y2])
            scores.append(pred.score.value)
            labels.append(pred.category.id)

        detections[img_path.stem] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "scores": torch.tensor(scores, dtype=torch.float32) if scores else torch.zeros((0,)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        }

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(image_paths)} images processed")

    return detections


def main():
    modality = "wide"
    weights_path = uc.weights_path(f"yolov8s_zoom")
    if not weights_path.exists():
        raise FileNotFoundError(
            f"no trained weights at {weights_path} -- train yolov8s_{modality} first "
            f"(python yolo_test.py or run_benchmark.py)"
        )

    test_images_dir = cfg.BENCHMARK_ROOT / modality / "test" / "images"
    test_labels_dir = cfg.BENCHMARK_ROOT / modality / "test" / "labels"

    print(f"Loading {weights_path} for SAHI sliced inference "
          f"(slice={cfg.IMG_SIZE}x{cfg.IMG_SIZE}, overlap={cfg.SAHI_SLICE_OVERLAP_RATIO})")
    detection_model = load_sahi_model(weights_path)

    print(f"Running sliced inference on {modality}/test ...")
    detections = collect_sahi_detections(detection_model, test_images_dir)

    ground_truth = bench_eval.load_ground_truth(test_images_dir, test_labels_dir)

    out_dir = cfg.RESULTS_ROOT / modality / f"yolov8s_{modality}_sahi"
    metrics = bench_eval.evaluate_and_save(ground_truth, detections, out_dir)

    print(f"\n=== yolov8s / {modality} / SAHI ===")
    print(f"precision : {metrics['precision']['overall']}")
    print(f"recall    : {metrics['recall']['overall']}")
    print(f"mAP@50    : {metrics['map50']['overall']}")
    print(f"mAP@50:95 : {metrics['map5095']['overall']}")
    print(f"\nfull results written to {out_dir}")


if __name__ == "__main__":
    main()
