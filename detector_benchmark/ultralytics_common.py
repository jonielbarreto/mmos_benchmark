"""Shared train+evaluate flow for the two Ultralytics-based models
(YOLOv8s, RT-DETR-l) -- the only difference between them is the model
class and checkpoint name, so this is one set of functions parametrized
by both, instead of duplicating the same training/inference/evaluation
code twice.

train() and evaluate() are separate on purpose: evaluate() only needs
weights already on disk (it never touches model.trainer, which only
exists in the process that actually ran .train()), so it can be run on
its own, in a fresh process, against weights trained earlier -- e.g.
after installing pycocotools on a machine where training already
finished but evaluation couldn't run yet.

squashed=True switches to the squash-resized dataset (see
build_squashed_dataset.py) for the ablation in
squash_resize_experiment.py: Ultralytics' default letterbox resize
(aspect-ratio-preserving, padded) vs. Faster R-CNN's plain squash
resize turned out to be a likely driver of Faster R-CNN's apparent
advantage in the main benchmark, so this retrains/re-evaluates
YOLO/RT-DETR with the same squash preprocessing instead of changing
(and having to retrain) Faster R-CNN. Scoring still always happens in
each image's TRUE native resolution against the original
(non-squashed) ground truth -- predictions made on a squashed image are
in that squashed image's own pixel space (640x640), so they're rescaled
back to native resolution the same way frcnn_test.py already does,
before being compared to ground truth. This keeps the squash/letterbox
ablation isolated to "what the network sees," not "what coordinate
system scoring happens in" -- conflating the two would quietly break
comparability with every other number in the benchmark.
"""
from pathlib import Path

import torch
from PIL import Image

import bench_config as cfg
import bench_eval


def weights_path(run_name: str) -> Path:
    """Deterministic from the project/name passed to model.train() below
    -- doesn't require the in-memory model.trainer object, so this works
    just as well in a process that never trained anything."""
    return cfg.RESULTS_ROOT / "runs" / run_name / "weights" / "best.pt"


def train(model_cls, checkpoint_name: str, modality: str, run_name: str, squashed: bool = False,
          optimizer: str | None = None, lr0: float | None = None) -> Path:
    device = cfg.DEVICE if torch.cuda.is_available() else "cpu"
    data_root = cfg.BENCHMARK_ROOT_SQUASHED if squashed else cfg.BENCHMARK_ROOT
    data_path = str(data_root / modality / "data.yaml")

    model = model_cls(checkpoint_name)
    train_kwargs = dict(
        data=data_path,
        epochs=cfg.EPOCHS,
        imgsz=cfg.IMG_SIZE,
        batch=cfg.BATCH_SIZE,
        patience=cfg.PATIENCE,
        device=device,
        workers=cfg.WORKERS,
        seed=cfg.SEED,
        val=True,
        amp=True,
        exist_ok=True,
        project=str(cfg.RESULTS_ROOT / "runs"),
        name=run_name,
    )
    # optimizer/lr0 left unset -> Ultralytics' optimizer='auto' heuristic
    # (SGD, lr0=0.01, once training iterations exceed 10k, which they do
    # here). That's the standard, literature-appropriate choice for YOLO.
    # It is NOT appropriate for RT-DETR: its transformer encoder/decoder
    # (attention, layer norm) is well-documented in the DETR-family
    # literature to train poorly/unstably under SGD, and the near-universal
    # choice there is AdamW at a low LR (~1e-4) -- rtdetr_test.py passes
    # optimizer="AdamW", lr0=1e-4 explicitly rather than relying on the
    # generic iteration-count heuristic, which wasn't designed with this
    # architecture's optimization landscape in mind.
    if optimizer is not None:
        train_kwargs["optimizer"] = optimizer
    if lr0 is not None:
        train_kwargs["lr0"] = lr0
    model.train(**train_kwargs)
    return Path(model.trainer.best)


def evaluate(model_cls, modality: str, run_name: str, best_path: Path | None = None,
             squashed: bool = False, iou: float | None = None) -> dict:
    device = cfg.DEVICE if torch.cuda.is_available() else "cpu"
    if best_path is None:
        best_path = weights_path(run_name)
    if not best_path.exists():
        raise FileNotFoundError(
            f"no trained weights at {best_path} -- train {run_name} first (run_benchmark.py without --eval-only)"
        )

    trained_model = model_cls(str(best_path))

    # Ground truth (and all scoring) always in native resolution, regardless
    # of squashed -- see module docstring.
    native_images_dir = cfg.BENCHMARK_ROOT / modality / "test" / "images"
    native_labels_dir = cfg.BENCHMARK_ROOT / modality / "test" / "labels"
    ground_truth = bench_eval.load_ground_truth(native_images_dir, native_labels_dir)

    predict_images_dir = (cfg.BENCHMARK_ROOT_SQUASHED if squashed else cfg.BENCHMARK_ROOT) / modality / "test" / "images"

    # conf=MAP_CONF_FLOOR (not a "real" operating threshold) so the full
    # detection set is available for the mAP curve; the single-point
    # precision/recall numbers apply their own fixed threshold afterward.
    # iou=None leaves Ultralytics' own default (0.7) untouched, for the
    # original runs' behavior; pass iou=0.5 to match Faster R-CNN's
    # explicit model.roi_heads.nms_thresh=0.5 (see frcnn_test.py) without
    # retraining anything -- NMS is an inference-time merge step only.
    predict_kwargs = dict(
        source=str(predict_images_dir),
        imgsz=cfg.IMG_SIZE,
        conf=cfg.MAP_CONF_FLOOR,
        device=device,
        verbose=False,
        stream=True,
    )
    if iou is not None:
        predict_kwargs["iou"] = iou
    results_gen = trained_model.predict(**predict_kwargs)

    detections: dict[str, dict] = {}
    for result in results_gen:
        stem = Path(result.path).stem
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu()  # Ultralytics rescales to its *input* image's resolution

        if squashed:
            # The input image here was the squashed 640x640 copy, so xyxy is
            # already in that space -- rescale to the true native resolution
            # using the original (non-squashed) image, same as
            # frcnn_test.py.collect_detections does.
            with Image.open(native_images_dir / f"{stem}.jpg") as im:
                native_w, native_h = im.size
            xyxy = xyxy.clone()
            xyxy[:, [0, 2]] *= native_w / cfg.IMG_SIZE
            xyxy[:, [1, 3]] *= native_h / cfg.IMG_SIZE

        detections[stem] = {
            "boxes": xyxy,
            "scores": boxes.conf.cpu(),
            "labels": boxes.cls.cpu().long(),
        }

    out_dir = cfg.RESULTS_ROOT / modality / run_name
    return bench_eval.evaluate_and_save(ground_truth, detections, out_dir)


def train_and_collect(model_cls, checkpoint_name: str, modality: str, run_name: str,
                       squashed: bool = False, iou: float | None = None,
                       optimizer: str | None = None, lr0: float | None = None):
    """Full pipeline: train() then evaluate(). Kept for run_benchmark.py's
    default (non --eval-only) path."""
    best_path = train(model_cls, checkpoint_name, modality, run_name, squashed=squashed,
                       optimizer=optimizer, lr0=lr0)
    metrics = evaluate(model_cls, modality, run_name, best_path=best_path, squashed=squashed, iou=iou)
    return metrics, best_path
