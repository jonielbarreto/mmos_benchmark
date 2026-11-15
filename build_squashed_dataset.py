"""Builds a squash-resized copy of mmos_benchmark for the YOLO/RT-DETR
squash-resize ablation (see squash_resize_experiment.py).

YOLO label files are normalized (cx, cy, w, h as fractions of image
width/height) and therefore completely resolution-independent -- an
image resized without preserving aspect ratio still has perfectly
correct labels, since "0.5" still means "the middle of the image"
regardless of what shape that image is. So this only needs to touch
images: labels are copied through unchanged.

Run once before squash_resize_experiment.py:
    python build_squashed_dataset.py
"""
import shutil

from PIL import Image

import bench_config as cfg

SPLITS = ["train", "val", "test"]


def build():
    for modality in cfg.MODALITIES:
        if modality == "screen":
            continue
        src_mod_dir = cfg.BENCHMARK_ROOT / modality
        dst_mod_dir = cfg.BENCHMARK_ROOT_SQUASHED / modality

        for split in SPLITS:
            src_images = src_mod_dir / split / "images"
            src_labels = src_mod_dir / split / "labels"
            dst_images = dst_mod_dir / split / "images"
            dst_labels = dst_mod_dir / split / "labels"
            dst_images.mkdir(parents=True, exist_ok=True)

            if dst_labels.exists():
                shutil.rmtree(dst_labels)
            shutil.copytree(src_labels, dst_labels)

            img_paths = sorted(src_images.glob("*.jpg"))
            for i, img_path in enumerate(img_paths):
                with Image.open(img_path) as im:
                    im = im.convert("RGB").resize((cfg.IMG_SIZE, cfg.IMG_SIZE))
                    im.save(dst_images / img_path.name, quality=95)
                if (i + 1) % 1000 == 0:
                    print(f"  {modality}/{split}: {i + 1}/{len(img_paths)}")

            print(f"{modality}/{split}: {len(img_paths)} images squashed to {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")

        (dst_mod_dir / "data.yaml").write_text(
            "train: train/images\n"
            "val: val/images\n"
            "test: test/images\n"
            "\n"
            "nc: 2\n"
            "names: ['0', '1']\n"
        )

    print(f"\nSquashed dataset written to {cfg.BENCHMARK_ROOT_SQUASHED}")


if __name__ == "__main__":
    build()
