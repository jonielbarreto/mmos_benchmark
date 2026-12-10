"""Squash-resize ablation: retrains/evaluates YOLOv8s and RT-DETR-l with
the same plain-resize preprocessing Faster R-CNN uses (squash to
IMG_SIZE x IMG_SIZE, no aspect-ratio-preserving letterbox padding),
instead of changing (and having to retrain) Faster R-CNN.

Run build_squashed_dataset.py once first. Then:

    python squash_resize_experiment.py                  # all 4 modalities, both models
    python squash_resize_experiment.py --modalities wide
    python squash_resize_experiment.py --eval-only       # weights already trained

Writes benchmark_results/<modality>/<yolov8s|rtdetr-l>_squash_<modality>/
{detections.json,metrics.txt}, alongside (not overwriting) the original
letterboxed runs, so both are available to compare.
"""
import argparse
import traceback

import bench_config as cfg

RUNNERS = {
    "yolov8s": lambda modality: __import__("yolo_test").run_squashed(modality),
    "rtdetr-l": lambda modality: __import__("rtdetr_test").run_squashed(modality),
}
EVALUATORS = {
    "yolov8s": lambda modality: __import__("yolo_test").evaluate_squashed(modality),
    "rtdetr-l": lambda modality: __import__("rtdetr_test").evaluate_squashed(modality),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--modalities", nargs="+", default=cfg.MODALITIES, choices=cfg.MODALITIES)
    parser.add_argument("--models", nargs="+", default=["yolov8s", "rtdetr-l"], choices=["yolov8s", "rtdetr-l"])
    args = parser.parse_args()

    runners = EVALUATORS if args.eval_only else RUNNERS

    for modality in args.modalities:
        for model_name in args.models:
            if model_name == "yolov8s" and modality == "screen":
                continue
            print(f"\n{'='*60}\n{model_name} (squash) / {modality}\n{'='*60}")
            try:
                metrics, best_path = runners[model_name](modality)
                print(f"OK -- weights: {best_path}")
                print(f"mAP50={metrics['map50']['overall']}  mAP50-95={metrics['map5095']['overall']}  "
                      f"P={metrics['precision']['overall']}  R={metrics['recall']['overall']}")
            except Exception:
                print(f"FAILED: {model_name}/{modality}")
                traceback.print_exc()


if __name__ == "__main__":
    main()
