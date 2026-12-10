"""Convert seq02's per-frame, track-ID-annotated YOLO labels (wide and thermal,
`class cx cy w h track_id`, normalized) into CVAT 1.1 XML, one file per modality,
so they can be uploaded to CVAT for manual cross-modal track-correspondence review.

Each distinct track_id becomes one <track>. Frames where the track has no label
(a gap between its first and last appearance) are filled with an explicit
outside="1" box so CVAT does not interpolate a straight line across the gap as if
the object were continuously visible. Every frame where the track actually has a
label is written as its own keyframe (dense, not sparse) -- this is a direct,
lossless re-expression of the source data, not a re-annotation.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

# Full per-sequence, track-ID-annotated YOLO labels -- part of the full MMOS
# annotation set, not shipped in this code repo. Point this at your own copy.
SRC_ROOT = Path(r"/path/to/annotations_track_full/seq02")
OUT_DIR = Path(r"/path/to/output")
MODALITIES = {
    "wide": (1920, 1080),
    "thermal": (640, 512),
}
N_FRAMES = 4060  # seq02: frames 0000000.txt .. 0004059.txt, both modalities


def load_frame(path, img_w, img_h):
    """Returns list of (track_id, cls, xtl, ytl, xbr, ybr) for one frame file."""
    out = []
    if not path.exists() or path.stat().st_size == 0:
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 6:
            raise ValueError(f"{path}: expected 6 columns (class cx cy w h track_id), got {len(parts)}: {line!r}")
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(x) for x in parts[1:5])
        track_id = int(float(parts[5]))
        cx, cy, w, h = cx * img_w, cy * img_h, w * img_w, h * img_h
        xtl, ytl = cx - w / 2, cy - h / 2
        xbr, ybr = cx + w / 2, cy + h / 2
        out.append((track_id, cls, xtl, ytl, xbr, ybr))
    return out


def build_tracks(modality, img_w, img_h):
    """Returns dict: track_id -> sorted list of (frame_idx, cls, xtl, ytl, xbr, ybr)."""
    tracks = {}
    class_warnings = []
    for frame_idx in range(N_FRAMES):
        path = SRC_ROOT / modality / f"{frame_idx:07d}.txt"
        for track_id, cls, xtl, ytl, xbr, ybr in load_frame(path, img_w, img_h):
            tracks.setdefault(track_id, []).append((frame_idx, cls, xtl, ytl, xbr, ybr))
    for track_id, boxes in tracks.items():
        boxes.sort(key=lambda b: b[0])
        classes = {b[1] for b in boxes}
        if len(classes) > 1:
            class_warnings.append((track_id, sorted(classes)))
    return tracks, class_warnings


def write_cvat_xml(modality, img_w, img_h, tracks, out_path):
    annotations = ET.Element("annotations")
    ET.SubElement(annotations, "version").text = "1.1"

    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = f"seq02_{modality}_tracks"
    ET.SubElement(task, "size").text = str(N_FRAMES)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created")
    ET.SubElement(task, "updated")
    ET.SubElement(task, "subset").text = "default"
    ET.SubElement(task, "start_frame").text = "0"
    ET.SubElement(task, "stop_frame").text = str(N_FRAMES - 1)
    ET.SubElement(task, "frame_filter")
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(N_FRAMES - 1)
    ET.SubElement(segment, "url")
    owner = ET.SubElement(task, "owner")
    ET.SubElement(owner, "username")
    ET.SubElement(owner, "email")
    labels = ET.SubElement(task, "labels")
    for cls_name, color in (("0", "#ff0000"), ("1", "#00ff00")):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = cls_name
        ET.SubElement(label, "color").text = color
        ET.SubElement(label, "type").text = "any"
        ET.SubElement(label, "attributes")
    orig_size = ET.SubElement(task, "original_size")
    ET.SubElement(orig_size, "width").text = str(img_w)
    ET.SubElement(orig_size, "height").text = str(img_h)
    ET.SubElement(meta, "dumped")

    for track_id in sorted(tracks):
        boxes = tracks[track_id]
        cls = boxes[0][1]
        track_el = ET.SubElement(annotations, "track", id=str(track_id), label=str(cls), source="manual")
        prev_frame = None
        for frame_idx, _cls, xtl, ytl, xbr, ybr in boxes:
            if prev_frame is not None and frame_idx > prev_frame + 1:
                # gap: mark the track as leaving view right after its last visible frame,
                # using the last-visible box's own coordinates (ignored by CVAT when outside=1)
                last_xtl, last_ytl, last_xbr, last_ybr = last_box
                ET.SubElement(track_el, "box", frame=str(prev_frame + 1), outside="1", occluded="0",
                              keyframe="1", xtl=f"{last_xtl:.2f}", ytl=f"{last_ytl:.2f}",
                              xbr=f"{last_xbr:.2f}", ybr=f"{last_ybr:.2f}", z_order="0")
            ET.SubElement(track_el, "box", frame=str(frame_idx), outside="0", occluded="0", keyframe="1",
                          xtl=f"{xtl:.2f}", ytl=f"{ytl:.2f}", xbr=f"{xbr:.2f}", ybr=f"{ybr:.2f}", z_order="0")
            prev_frame = frame_idx
            last_box = (xtl, ytl, xbr, ybr)

    ET.indent(annotations, space="  ")
    tree = ET.ElementTree(annotations)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


for modality, (img_w, img_h) in MODALITIES.items():
    tracks, class_warnings = build_tracks(modality, img_w, img_h)
    out_path = OUT_DIR / f"seq02_{modality}_tracks_cvat11.xml"
    write_cvat_xml(modality, img_w, img_h, tracks, out_path)
    n_boxes = sum(len(b) for b in tracks.values())
    print(f"{modality}: {len(tracks)} tracks, {n_boxes} labeled frames -> {out_path}")
    if class_warnings:
        print(f"  WARNING: {len(class_warnings)} track id(s) have inconsistent class across frames:")
        for tid, classes in class_warnings:
            print(f"    track_id={tid}: classes={classes}")
