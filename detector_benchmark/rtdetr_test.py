"""RT-DETR-l training + evaluation, one run per modality.

Fixed from the previous draft: `get_model(video)` was called as
`get_model()` (missing arg) and `train_rtdetr(data_path, model)` didn't
match its own 3-argument definition `(data_path, yaml_path,
checkpoint_path)` -- this script could not have run as written.
Hyperparameters (batch=16, device="0,1", no seed) also didn't match
yolo_test.py; now both go through the same bench_config.py /
ultralytics_common.py / bench_eval.py path as yolo_test.py, so the two
Ultralytics models are trained/evaluated under identical conditions.

Optimizer is the one deliberate exception to "identical conditions":
RT-DETR's transformer encoder/decoder is well-documented in the
DETR-family literature to train poorly/unstably under SGD (which is
what Ultralytics' optimizer='auto' heuristic picks here, same as YOLO,
since training iterations exceed its 10k auto-switch threshold).
AdamW at a low LR is the near-universal standard for this architecture
family, so it's set explicitly here rather than left to a heuristic
that wasn't designed with RT-DETR's optimization landscape in mind --
this is a correctness fix, not a "typical practice" choice to disclose
and leave alone the way augmentation/capacity differences are.
"""
from ultralytics import RTDETR

import bench_config as cfg
import ultralytics_common as uc

RTDETR_OPTIMIZER = "AdamW"
RTDETR_LR0 = 1e-4


def run(modality: str):
    return uc.train_and_collect(RTDETR, "rtdetr-l.pt", modality, run_name=f"rtdetr-l_{modality}",
                                 optimizer=RTDETR_OPTIMIZER, lr0=RTDETR_LR0)


def evaluate(modality: str):
    """Evaluates the already-trained weights for this modality without
    retraining -- see ultralytics_common.evaluate()."""
    run_name = f"rtdetr-l_{modality}"
    metrics = uc.evaluate(RTDETR, modality, run_name)
    return metrics, uc.weights_path(run_name)


def evaluate_iou_match(modality: str):
    """Re-evaluates the already-trained (letterboxed) weights with NMS
    iou=0.5, matching Faster R-CNN's model.roi_heads.nms_thresh -- no
    retraining, inference-time only. See
    ultralytics_common.evaluate(iou=...)."""
    run_name = f"rtdetr-l_iou50_{modality}"
    metrics = uc.evaluate(RTDETR, modality, run_name,
                           best_path=uc.weights_path(f"rtdetr-l_{modality}"), iou=0.5)
    return metrics, uc.weights_path(f"rtdetr-l_{modality}")


def run_squashed(modality: str):
    """Squash-resize ablation -- see squash_resize_experiment.py.
    Bundles the NMS iou=0.5 match (see evaluate_iou_match) and the
    AdamW optimizer fix (see module docstring) into the same retraining
    pass, since there's no reason to make these separate retraining
    passes once you're already retraining for the squash ablation."""
    run_name = f"rtdetr-l_squash_{modality}"
    return uc.train_and_collect(RTDETR, "rtdetr-l.pt", modality, run_name=run_name, squashed=True, iou=0.5,
                                 optimizer=RTDETR_OPTIMIZER, lr0=RTDETR_LR0)


def evaluate_squashed(modality: str):
    run_name = f"rtdetr-l_squash_{modality}"
    metrics = uc.evaluate(RTDETR, modality, run_name, squashed=True, iou=0.5)
    return metrics, uc.weights_path(run_name)


def main():
    for modality in cfg.MODALITIES:
        print(f"\n=== rtdetr-l / {modality} ===")
        metrics, best_path = run(modality)
        print(f"best weights: {best_path}")
        print(metrics)


if __name__ == "__main__":
    main()
