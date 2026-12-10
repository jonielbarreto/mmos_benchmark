"""List every track ID present in the reviewed seq02 wide/thermal exports (CVAT ->
YOLO-with-track-id format: `class cx cy w h track_id` per line), with each track's
class, first-appearance frame, last-appearance frame, and frame count -- to support
building a manual cross-modal (wide track_id <-> thermal track_id) correspondence.
"""
import csv
from pathlib import Path

# Manually-reviewed, track-ID-bearing per-frame YOLO labels (CVAT export) --
# part of the full MMOS annotation set, not shipped in this code repo.
SOURCES = {
    "wide": Path(r"/path/to/wide-seq02/labels/train"),
    "thermal": Path(r"/path/to/thermal-seq02/labels/train"),
}
OUT_DIR = Path(r"/path/to/output")


def frame_idx_from_name(path):
    return int(path.stem)


for modality, label_dir in SOURCES.items():
    tracks = {}  # track_id -> {"classes": set, "frames": [int, ...]}
    files = sorted(label_dir.glob("*.txt"))
    for f in files:
        frame_idx = frame_idx_from_name(f)
        text = f.read_text()
        if not text.strip():
            continue
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(f"{f}: expected 6 columns, got {len(parts)}: {line!r}")
            cls = int(float(parts[0]))
            track_id = int(float(parts[5]))
            rec = tracks.setdefault(track_id, {"classes": set(), "frames": []})
            rec["classes"].add(cls)
            rec["frames"].append(frame_idx)

    rows = []
    mixed_class_ids = []
    for track_id, rec in tracks.items():
        frames = sorted(rec["frames"])
        classes = sorted(rec["classes"])
        if len(classes) > 1:
            mixed_class_ids.append((track_id, classes))
        rows.append({
            "track_id": track_id,
            "class": classes[0] if len(classes) == 1 else "/".join(map(str, classes)),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "n_frames": len(frames),
        })
    rows.sort(key=lambda r: r["first_frame"])

    out_path = OUT_DIR / f"seq02_{modality}_track_id_list.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track_id", "class", "first_frame", "last_frame", "n_frames"])
        w.writeheader()
        w.writerows(rows)

    print(f"{modality}: {len(rows)} track IDs, file range {frame_idx_from_name(files[0])}-{frame_idx_from_name(files[-1])} "
          f"({len(files)} labeled files) -> {out_path}")
    if mixed_class_ids:
        print(f"  WARNING: {len(mixed_class_ids)} track id(s) have inconsistent class across frames:")
        for tid, classes in mixed_class_ids:
            print(f"    track_id={tid}: classes={classes}")
