"""Quick check: re-evaluate the already-trained (letterboxed) YOLOv8s
and RT-DETR-l weights with NMS iou=0.5, matching Faster R-CNN's
explicit model.roi_heads.nms_thresh=0.5 (Ultralytics' own default is
0.7). No retraining -- NMS is an inference-time box-merge step, so this
only reruns prediction + scoring against weights already on disk.

Writes to benchmark_results/<modality>/<yolov8s|rtdetr-l>_iou50_<modality>/,
separate from both the original runs and the squash-resize experiment,
so all three are available side by side.

    python iou_match_eval.py
    python iou_match_eval.py --modalities wide screen
"""
import argparse
import traceback

import bench_config as cfg

EVALUATORS = {
    "yolov8s": lambda modality: __import__("yolo_test").evaluate_iou_match(modality),
    "rtdetr-l": lambda modality: __import__("rtdetr_test").evaluate_iou_match(modality),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modalities", nargs="+", default=cfg.MODALITIES, choices=cfg.MODALITIES)
    parser.add_argument("--models", nargs="+", default=["yolov8s", "rtdetr-l"], choices=["yolov8s", "rtdetr-l"])
    args = parser.parse_args()

    for modality in args.modalities:
        for model_name in args.models:
            print(f"\n{'='*60}\n{model_name} (iou=0.5) / {modality}\n{'='*60}")
            try:
                metrics, weights_used = EVALUATORS[model_name](modality)
                print(f"OK -- weights: {weights_used}")
                print(f"mAP50={metrics['map50']['overall']}  mAP50-95={metrics['map5095']['overall']}  "
                      f"P={metrics['precision']['overall']}  R={metrics['recall']['overall']}")
            except Exception:
                print(f"FAILED: {model_name}/{modality}")
                traceback.print_exc()


if __name__ == "__main__":
    main()
