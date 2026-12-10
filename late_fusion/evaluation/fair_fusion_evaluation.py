"""Fair evaluation of geometric late fusion (full-inclusion) for seq02, using the
user's manually-reviewed, cross-modally-linked track IDs instead of homography-based
heuristics to decide ground-truth object identity across wide and thermal.

Pipeline:
  1. Parse the manual thermal_to_wide_track_mapping.md / wide_to_thermal_track_mapping.md
     correspondence tables (Seq02 section only) into a union-find over (modality, track_id) nodes
     -- a connected component = one canonical real-world object, however many
     track IDs (in either modality, due to tracker breaks) it took to cover it.
  2. Load the manually-reviewed per-frame track labels (CVAT -> YOLO-with-track-id
     export) for wide and thermal, remap classes with the project's own
     {0:0,1:1,2:0,3:0} convention, and attach each per-frame box to its canonical
     object via the union-find.
  3. Evaluate all 1,874 seq02 test frames: labels are exported one file per frame
     (empty where there are no objects), so a missing file means a genuinely empty
     frame for that modality, not an unreviewed one.
  4. Per frame: run the existing gated cross-modal DETECTION matching (unchanged)
     to decide which thermal detections are unmatched; pool every wide detection
     and every unmatched-thermal detection into one list, sorted by confidence
     descending; each detection claims, at most once, the best available
     (same-class, not-yet-claimed) canonical object in its own appropriate
     coordinate space (wide-space box for wide-origin, native thermal-space box
     for thermal-origin) -- this is what prevents one physical object from being
     credited twice.
  5. Report wide-only vs full-native-reconciled precision/recall at conf_thr=0.5.
"""
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fusion"))
from local_fusion import (Detection, transform_box_base_point, gated_match,  # noqa: E402
                           GATE_FACTOR, GATE_PX, load_by_stem, WIDE_DETS_PATH, THERMAL_DETS_PATH, HOMOGRAPHY_PATH)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "alignment"))
from geometry import WIDE_SIZE, THERMAL_SIZE  # noqa: E402

# Correspondence tables are shipped in this repo (see
# data/late_fusion/ground_truth_correspondence/README or the late_fusion/README).
MAPPING_DIR = REPO_ROOT / "data" / "late_fusion" / "ground_truth_correspondence"

# Track-ID-bearing per-frame YOLO labels for seq02 wide/thermal. This repo ships
# a PRELIMINARY set (raw per-modality tracker output, not yet manually reviewed)
# at data/late_fusion/track_labels_preliminary/{wide,thermal}/seq02/labels/ --
# used below by default. The paper's reported numbers were produced from a
# manually-reviewed/corrected version of this same data (via CVAT review of
# evaluation/convert_seq02_tracks_to_cvat.py's export), which is NOT shipped --
# point these at that copy instead if you have it.
NEW_WIDE_GT_DIR = REPO_ROOT / "data" / "late_fusion" / "track_labels_preliminary" / "wide" / "seq02" / "labels"
NEW_THERMAL_GT_DIR = REPO_ROOT / "data" / "late_fusion" / "track_labels_preliminary" / "thermal" / "seq02" / "labels"

CONF = 0.5
SHIFT = 1
IOU_THRESHOLD = 0.5
CLASS_REMAP = {0: 0, 1: 1, 2: 0, 3: 0}
# Labels were re-exported to cover every frame of seq02 (one file per frame, empty
# where there are no objects), so no frame-range restriction is needed any more --
# all 1,874 test frames are evaluated.


# ---------------------------------------------------------------- union-find
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def parse_seq02_table(path):
    """Parses the markdown table's Seq02 section: rows '| id | first_frame | OTHER |'.
    Returns list of (this_id, [other_ids]) with '-' -> [] and 'A/B' -> [A, B]."""
    text = path.read_text(encoding="utf-8")
    seq02_block = text.split("### Seq02", 1)[1]
    seq02_block = seq02_block.split("### Seq05", 1)[0] if "### Seq05" in seq02_block else seq02_block
    out = []
    for line in seq02_block.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3 or not re.fullmatch(r"\d+", cells[0]):
            continue  # header / separator rows
        this_id = int(cells[0])
        other_raw = cells[2]
        if other_raw in ("-", ""):
            others = []
        else:
            others = [int(x) for x in other_raw.split("/")]
        out.append((this_id, others))
    return out


uf = UnionFind()
thermal_to_wide = parse_seq02_table(MAPPING_DIR / "thermal_to_wide_track_mapping.md")
wide_to_thermal = parse_seq02_table(MAPPING_DIR / "wide_to_thermal_track_mapping.md")
for t_id, w_ids in thermal_to_wide:
    uf.find(("thermal", t_id))
    for w_id in w_ids:
        uf.union(("thermal", t_id), ("wide", w_id))
for w_id, t_ids in wide_to_thermal:
    uf.find(("wide", w_id))
    for t_id in t_ids:
        uf.union(("wide", w_id), ("thermal", t_id))

components = {}
for node in list(uf.parent):
    components.setdefault(uf.find(node), set()).add(node)
n_cross_modal = sum(1 for comp in components.values()
                     if any(m == "wide" for m, _ in comp) and any(m == "thermal" for m, _ in comp))
n_multi_id_one_side = sum(1 for comp in components.values()
                           if len([n for n in comp if n[0] == "wide"]) > 1
                           or len([n for n in comp if n[0] == "thermal"]) > 1)
print(f"canonical objects: {len(components)} total, {n_cross_modal} span both modalities, "
      f"{n_multi_id_one_side} needed >1 track id on at least one side")


def canonical_id(modality, track_id):
    return uf.find((modality, track_id))


# ---------------------------------------------------------------- GT loading
def load_track_frame(label_dir, frame_idx, img_w, img_h):
    """Returns list of (track_id, cls, box) for one frame; [] if no file (empty frame)."""
    path = label_dir / f"{frame_idx:07d}.txt"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        cls = CLASS_REMAP[int(float(parts[0]))]
        cx, cy, w, h = (float(x) for x in parts[1:5])
        track_id = int(float(parts[5]))
        cx, cy, w, h = cx * img_w, cy * img_h, w * img_w, h * img_h
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        out.append((track_id, cls, box))
    return out


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


# ---------------------------------------------------------------- main eval
M = np.load(HOMOGRAPHY_PATH)
wide_by_stem = load_by_stem(WIDE_DETS_PATH)
thermal_by_stem_raw = load_by_stem(THERMAL_DETS_PATH)
ww, wh = WIDE_SIZE
tw, th = THERMAL_SIZE


def shift_stem(stem, delta):
    m = re.match(r"(.*?)(\d+)$", stem)
    prefix, num = m.group(1), m.group(2)
    return f"{prefix}{int(num) + delta:0{len(num)}d}"


stems = sorted(wide_by_stem.keys())
usable_stems = stems  # every frame now has a GT file (possibly empty) in both modalities
print(f"test frames evaluated: {len(usable_stems)} / {len(stems)} (full test split)")

gt_total = {0: 0, 1: 0}
gt_breakdown = {"both": {0: 0, 1: 0}, "wide_only_annot": {0: 0, 1: 0}, "thermal_only_annot": {0: 0, 1: 0}}
class_conflicts = 0
counts = {"wide_only": {0: [0, 0], 1: [0, 0]}, "full_reconciled": {0: [0, 0], 1: [0, 0]}}  # [tp, fp]
double_count_prevented = 0

for stem in usable_stems:
    idx = int(stem.split("_")[1])
    t_idx = idx + SHIFT

    wide_gt_raw = load_track_frame(NEW_WIDE_GT_DIR, idx, ww, wh)
    thermal_gt_raw = load_track_frame(NEW_THERMAL_GT_DIR, t_idx, tw, th)

    # canonical object -> {"wide": box, "thermal": box, "classes": set}
    frame_objects = {}
    for track_id, cls, box in wide_gt_raw:
        cid = canonical_id("wide", track_id)
        rec = frame_objects.setdefault(cid, {"classes": set()})
        rec["wide"] = box
        rec["classes"].add(cls)
    for track_id, cls, box in thermal_gt_raw:
        cid = canonical_id("thermal", track_id)
        rec = frame_objects.setdefault(cid, {"classes": set()})
        rec["thermal"] = box
        rec["classes"].add(cls)

    for cid, rec in frame_objects.items():
        classes = rec["classes"]
        if len(classes) > 1:
            class_conflicts += 1
        cls = sorted(classes)[0]
        rec["cls"] = cls
        gt_total[cls] += 1
        has_w, has_t = "wide" in rec, "thermal" in rec
        if has_w and has_t:
            gt_breakdown["both"][cls] += 1
        elif has_w:
            gt_breakdown["wide_only_annot"][cls] += 1
        else:
            gt_breakdown["thermal_only_annot"][cls] += 1

    wd = [d for d in wide_by_stem.get(stem, []) if d.score >= CONF]
    t_stem = shift_stem(stem, SHIFT)
    td_native = [d for d in thermal_by_stem_raw.get(t_stem, []) if d.score >= CONF]
    thermal_proj = [Detection(box=transform_box_base_point(d.box, M), score=d.score, cls=d.cls) for d in td_native]
    matched, unmatched_w, unmatched_t = gated_match(wd, thermal_proj, GATE_FACTOR, GATE_PX)

    # ---- wide_only condition: proper one-to-one claiming, wide detections only ----
    pool_wide_only = sorted(range(len(wd)), key=lambda i: -wd[i].score)
    claimed_wide_only = set()
    for i in pool_wide_only:
        d = wd[i]
        best_iou, best_cid = 0.0, None
        for cid, rec in frame_objects.items():
            if rec["cls"] != d.cls or "wide" not in rec or cid in claimed_wide_only:
                continue
            v = iou_xyxy(d.box, rec["wide"])
            if v > best_iou:
                best_iou, best_cid = v, cid
        if best_iou >= IOU_THRESHOLD:
            claimed_wide_only.add(best_cid)
            counts["wide_only"][d.cls][0] += 1
        else:
            counts["wide_only"][d.cls][1] += 1

    # ---- full_reconciled condition: pooled wide + unmatched-thermal, shared claims ----
    pooled = [("wide", i, wd[i].cls, wd[i].score) for i in range(len(wd))]
    pooled += [("thermal", j, td_native[j].cls, td_native[j].score) for j in unmatched_t]
    pooled.sort(key=lambda r: -r[3])
    claimed = set()
    for origin, i, cls, score in pooled:
        box = wd[i].box if origin == "wide" else td_native[i].box
        space = "wide" if origin == "wide" else "thermal"
        best_iou, best_cid = 0.0, None
        for cid, rec in frame_objects.items():
            if rec["cls"] != cls or space not in rec or cid in claimed:
                continue
            v = iou_xyxy(box, rec[space])
            if v > best_iou:
                best_iou, best_cid = v, cid
        if best_iou >= IOU_THRESHOLD:
            claimed.add(best_cid)
            counts["full_reconciled"][cls][0] += 1
            if origin == "thermal" and best_cid in claimed_wide_only:
                double_count_prevented += 1
        else:
            counts["full_reconciled"][cls][1] += 1

print(f"\nclass conflicts within one canonical object (frame-level): {class_conflicts}")
print(f"GT totals: class_0={gt_total[0]} class_1={gt_total[1]} overall={gt_total[0] + gt_total[1]}")
for k in ("both", "wide_only_annot", "thermal_only_annot"):
    b = gt_breakdown[k]
    print(f"  GT instances with {k}: class_0={b[0]} class_1={b[1]} overall={b[0]+b[1]}")
print(f"(informational) thermal-origin claims that would have double-counted an already-wide-claimed object "
      f"(now correctly prevented): {double_count_prevented}")

# recall-denominator choice per reported condition: "wide_gt" = objects actually
# annotated in Wide (both + wide_only_annot); "union_gt" = every canonical object
# (both + wide_only_annot + thermal_only_annot) = gt_total.
wide_gt_total = {cls: gt_breakdown["both"][cls] + gt_breakdown["wide_only_annot"][cls] for cls in (0, 1)}

conditions = [
    ("Wide-only (Wide GT)", "wide_only", wide_gt_total),
    ("Wide-only (Union GT)", "wide_only", gt_total),
    ("Fused (Union GT)", "full_reconciled", gt_total),
]

print(f"\n{'condition':24s} {'class':8s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'precision':>10s} {'recall':>8s}")
for label, cfg, denom in conditions:
    tot_tp = tot_fp = tot_fn = 0
    tot_denom = denom[0] + denom[1]
    for cls in (0, 1):
        tp, fp = counts[cfg][cls]
        fn = denom[cls] - tp
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        p = tp / (tp + fp) if (tp + fp) else float("nan")
        r = tp / denom[cls] if denom[cls] else float("nan")
        print(f"{label:24s} class_{cls}  {tp:6d} {fp:6d} {fn:6d} {p:10.4f} {r:8.4f}")
    p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else float("nan")
    r = tot_tp / tot_denom if tot_denom else float("nan")
    print(f"{label:24s} {'overall':8s}  {tot_tp:6d} {tot_fp:6d} {tot_fn:6d} {p:10.4f} {r:8.4f}")
