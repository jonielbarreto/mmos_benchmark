"""Faster R-CNN (ResNet-50 FPN) training + evaluation, one run per modality.

The previous draft had no training loop at all -- `main()` only loaded
a pretrained checkpoint (`{video}_best_model.pth`) from a path that
doesn't exist in this project and never created one. This version adds
an actual training loop (torchvision detection models don't ship a
`.train()` convenience method like Ultralytics does, so it has to be
written out: forward pass, loss, backward, optimizer step, plus a
validation pass each epoch for early stopping).

Hyperparameters pinned to bench_config.py (image size, epoch budget,
batch size, early-stopping patience, seed) match yolo_test.py and
rtdetr_test.py. What can't be made identical: Ultralytics' internal
optimizer/LR-schedule/augmentation recipe vs. a from-scratch torchvision
training loop. Here that's SGD with the learning rate from torchvision's
own reference detection training recipe, scaled for batch=8, and cosine
annealing over the epoch budget -- a standard, documented choice for
fine-tuning this architecture, not an attempt to literally reproduce
Ultralytics' internals (see bench_config.py's docstring).

Faster R-CNN reserves class 0 for background, so dataset labels are
YOLO class + 1 while training; predictions are shifted back by -1
before being hashed into bench_eval, so the common evaluation code
only ever sees the original {0, 1} class ids, matching YOLO/RT-DETR.

Training happens at IMG_SIZE x IMG_SIZE (plain resize, not letterboxed,
matching how the dataset is read); evaluation rescales predicted boxes
back to each image's native resolution before handing them to
bench_eval, so "small/medium/large" means the same physical thing as
it does for the Ultralytics models (which evaluate at native
resolution by default).
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

import bench_config as cfg
import bench_eval


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class YoloDetectionDataset(Dataset):
    """Reads a mmos_benchmark/<modality>/<split> folder. Images are
    resized to IMG_SIZE x IMG_SIZE for the network; each sample also
    carries its native (width, height) so predictions can be rescaled
    back for evaluation."""

    def __init__(self, data_yaml: Path, split: str):
        with open(data_yaml) as f:
            data_config = yaml.safe_load(f)
        base_dir = data_yaml.parent
        self.img_dir = base_dir / data_config[split]  # data.yaml's train/val/test already point at "<split>/images"
        self.label_dir = Path(str(self.img_dir).replace("images", "labels"))
        self.img_files = sorted(p for p in self.img_dir.iterdir() if p.suffix == ".jpg")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            native_w, native_h = im.size
            img = im.resize((cfg.IMG_SIZE, cfg.IMG_SIZE))
        img_tensor = to_tensor(img)

        label_path = self.label_dir / f"{img_path.stem}.txt"
        boxes, labels = [], []
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
                xmin = (cx - bw / 2) * cfg.IMG_SIZE
                ymin = (cy - bh / 2) * cfg.IMG_SIZE
                xmax = (cx + bw / 2) * cfg.IMG_SIZE
                ymax = (cy + bh / 2) * cfg.IMG_SIZE
                if xmax > xmin and ymax > ymin:
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(cls + 1)  # +1: torchvision class 0 == background

        boxes_t = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
            "stem": img_path.stem,
            "native_w": native_w,
            "native_h": native_h,
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def get_model(num_real_classes: int):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=cfg.IMG_SIZE, max_size=cfg.IMG_SIZE)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_real_classes + 1)  # +1: background
    return model


@torch.no_grad()
def validation_loss(model, data_loader, device) -> float:
    """torchvision detection models only return a loss dict in train()
    mode (eval() mode returns detections instead), so this keeps the
    model in train() but runs under no_grad -- the standard workaround
    for getting a comparable validation loss without updating weights."""
    model.train()
    total = 0.0
    n = 0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items() if k in ("boxes", "labels")} for t in targets]
        loss_dict = model(images, targets)
        total += sum(loss_dict.values()).item()
        n += 1
    return total / max(n, 1)


def train_frcnn(modality: str, run_name: str):
    set_seed(cfg.SEED)
    device = torch.device(f"cuda:{cfg.DEVICE}" if torch.cuda.is_available() else "cpu")

    data_yaml = cfg.BENCHMARK_ROOT / modality / "data.yaml"
    train_ds = YoloDetectionDataset(data_yaml, "train")
    val_ds = YoloDetectionDataset(data_yaml, "val")

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
                               num_workers=cfg.WORKERS, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                             num_workers=cfg.WORKERS, collate_fn=collate_fn)

    model = get_model(cfg.NUM_CLASSES).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    # torchvision detection reference-training LR (0.02 @ batch=16),
    # scaled linearly for cfg.BATCH_SIZE -- a standard, documented
    # starting point for fine-tuning this architecture.
    lr = 0.02 * (cfg.BATCH_SIZE / 16)
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    weights_dir = cfg.RESULTS_ROOT / modality / run_name / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.EPOCHS):
        model.train()
        train_loss_total = 0.0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets_dev = [{k: v.to(device) for k, v in t.items() if k in ("boxes", "labels")} for t in targets]

            loss_dict = model(images, targets_dev)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item()

        scheduler.step()
        val_loss = validation_loss(model, val_loader, device)
        print(f"[{modality}] epoch {epoch+1}/{cfg.EPOCHS}  train_loss={train_loss_total/len(train_loader):.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            torch.save(best_state, weights_dir / "best.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.PATIENCE:
                print(f"[{modality}] early stopping at epoch {epoch+1} (no val improvement for {cfg.PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)
    return model, device, weights_dir / "best.pt"


@torch.no_grad()
def collect_detections(model, modality: str, device) -> dict[str, dict]:
    model.eval()
    model.roi_heads.score_thresh = cfg.MAP_CONF_FLOOR  # keep the full detection set for the mAP curve
    model.roi_heads.nms_thresh = 0.5
    # torchvision defaults to 100 detections/image; Ultralytics' predict()
    # defaults to max_det=300 and is never overridden in ultralytics_common.py
    # -- at MAP_CONF_FLOOR this cap is reachable and silently truncates
    # whichever model hits it first. Matched to Ultralytics' default here
    # rather than lowering Ultralytics to 100, since this is a cap, not a
    # quality setting, and shouldn't discard real detections if the dataset
    # is ever denser than expected.
    model.roi_heads.detections_per_img = 300

    data_yaml = cfg.BENCHMARK_ROOT / modality / "data.yaml"
    test_ds = YoloDetectionDataset(data_yaml, "test")
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                              num_workers=cfg.WORKERS, collate_fn=collate_fn)

    detections: dict[str, dict] = {}
    for images, targets in test_loader:
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)

        for out, tgt in zip(outputs, targets):
            scale_x = tgt["native_w"] / cfg.IMG_SIZE
            scale_y = tgt["native_h"] / cfg.IMG_SIZE
            boxes = out["boxes"].cpu().clone()
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
            labels = out["labels"].cpu() - 1  # undo the +1 background offset

            detections[tgt["stem"]] = {
                "boxes": boxes,
                "scores": out["scores"].cpu(),
                "labels": labels,
            }
    return detections


def frcnn_weights_path(modality: str) -> Path:
    """Deterministic from where train_frcnn() saves checkpoints -- doesn't
    require anything from an in-memory training run, so this works just
    as well in a process that never trained anything."""
    return cfg.RESULTS_ROOT / modality / f"frcnn_{modality}" / "weights" / "best.pt"


def load_trained_model(modality: str, weights_path: Path | None = None):
    device = torch.device(f"cuda:{cfg.DEVICE}" if torch.cuda.is_available() else "cpu")
    if weights_path is None:
        weights_path = frcnn_weights_path(modality)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"no trained weights at {weights_path} -- train frcnn_{modality} first (run_benchmark.py without --eval-only)"
        )

    model = get_model(cfg.NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model, device


def _run_eval(modality: str, model, device, run_name: str, best_path: Path):
    detections = collect_detections(model, modality, device)

    test_images_dir = cfg.BENCHMARK_ROOT / modality / "test" / "images"
    test_labels_dir = cfg.BENCHMARK_ROOT / modality / "test" / "labels"
    ground_truth = bench_eval.load_ground_truth(test_images_dir, test_labels_dir)

    out_dir = cfg.RESULTS_ROOT / modality / run_name
    metrics = bench_eval.evaluate_and_save(ground_truth, detections, out_dir)
    return metrics, best_path


def run(modality: str):
    run_name = f"frcnn_{modality}"
    model, device, best_path = train_frcnn(modality, run_name)
    return _run_eval(modality, model, device, run_name, best_path)


def evaluate(modality: str):
    """Evaluates the already-trained weights for this modality without
    retraining."""
    model, device = load_trained_model(modality)
    return _run_eval(modality, model, device, f"frcnn_{modality}", frcnn_weights_path(modality))


def main():
    for modality in cfg.MODALITIES:
        print(f"\n=== frcnn / {modality} ===")
        metrics, best_path = run(modality)
        print(f"best weights: {best_path}")
        print(metrics)


if __name__ == "__main__":
    main()
