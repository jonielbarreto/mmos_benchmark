"""YOLOv8s training + evaluation, one run per modality.

Fixed from the previous draft: `train_model` referenced `torch` without
importing it, and hyperparameters (batch size, workers, no seed, no
shared image size constant) weren't aligned with the other two models.
Training, inference and metrics now all go through bench_config.py /
ultralytics_common.py / bench_eval.py so this stays identical in spirit
to rtdetr_test.py -- only the model class and checkpoint differ.
"""
from ultralytics import YOLO

import bench_config as cfg
import ultralytics_common as uc


def run(modality: str):
    return uc.train_and_collect(YOLO, "yolov8s.pt", modality, run_name=f"yolov8s_{modality}")


def evaluate(modality: str):
    """Evaluates the already-trained weights for this modality without
    retraining -- see ultralytics_common.evaluate()."""
    run_name = f"yolov8s_{modality}"
    metrics = uc.evaluate(YOLO, modality, run_name)
    return metrics, uc.weights_path(run_name)


def evaluate_iou_match(modality: str):
    """Re-evaluates the already-trained (letterboxed) weights with NMS
    iou=0.5, matching Faster R-CNN's model.roi_heads.nms_thresh -- no
    retraining, inference-time only. See
    ultralytics_common.evaluate(iou=...)."""
    run_name = f"yolov8s_iou50_{modality}"
    metrics = uc.evaluate(YOLO, modality, run_name,
                           best_path=uc.weights_path(f"yolov8s_{modality}"), iou=0.5)
    return metrics, uc.weights_path(f"yolov8s_{modality}")


def run_squashed(modality: str):
    """Squash-resize ablation -- see squash_resize_experiment.py.
    Bundles the NMS iou=0.5 match (see evaluate_iou_match) into the same
    retraining pass, since there's no reason to make this a separate
    third evaluation once you're already retraining."""
    run_name = f"yolov8s_squash_{modality}"
    return uc.train_and_collect(YOLO, "yolov8s.pt", modality, run_name=run_name, squashed=True, iou=0.5)


def evaluate_squashed(modality: str):
    run_name = f"yolov8s_squash_{modality}"
    metrics = uc.evaluate(YOLO, modality, run_name, squashed=True, iou=0.5)
    return metrics, uc.weights_path(run_name)


def main():
    for modality in cfg.MODALITIES:
        print(f"\n=== yolov8s / {modality} ===")
        metrics, best_path = run(modality)
        print(f"best weights: {best_path}")
        print(metrics)


if __name__ == "__main__":
    main()
