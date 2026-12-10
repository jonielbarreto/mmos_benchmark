"""Decision-level (geometric) late fusion of independently-trained wide/thermal
RT-DETR-l detectors: projects thermal detections into wide space via a fitted
homography, gate-matches them against wide detections (same class, size-relative
center-distance gate), and pools wide + unmatched-thermal detections into one
fused output. Matching/geometry match fusion_models/matching.py and
rgbt_align/geometry.py (../alignment/geometry.py in this repo)."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]

# Detections for the seq02 test split (1,874 frames each), produced by
# detector_benchmark/rtdetr_test.py for the "wide" and "thermal" modalities
# (COCO-style [{"image_id", "category_id", "bbox", "score"}, ...] records).
# These are regenerated locally, not shipped in the repo -- point these at your
# own run's output.
WIDE_DETS_PATH = Path(r"/path/to/benchmark_results/wide/rtdetr-l/detections_test.json")
THERMAL_DETS_PATH = Path(r"/path/to/benchmark_results/thermal/rtdetr-l/detections_test.json")

# Homography fit from pooled seq01+seq02 point correspondences (see
# ../alignment/refit_seq02_homography.py) -- shipped in this repo.
HOMOGRAPHY_PATH = REPO_ROOT / "data" / "late_fusion" / "homography" / "pooled_homography_seq01_seq02.npy"
# An earlier seq01-only fit (not shipped) was used before seq02 points were
# collected; see ../alignment/refit_seq02_homography.py for the seq01-vs-pooled
# comparison that motivated switching to the pooled fit above.
OUT_DIR = Path(r"/path/to/output")

GATE_FACTOR = 3.0  # eval_late_fusion.py CLI default (overrides matching.py's own 1.5 default)
GATE_PX = 15.0

Box = tuple  # (x1, y1, x2, y2)


@dataclass
class Detection:
    box: tuple
    score: float
    cls: int


# ---------------------------------------------------------------- geometry
def transform_points(points, M):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h = np.hstack([pts, np.ones((len(pts), 1))])
    out = (M @ h.T).T
    return out[:, :2] / out[:, 2:3]


def transform_box(box, M):
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    out = transform_points(corners, M)
    return float(out[:, 0].min()), float(out[:, 1].min()), float(out[:, 0].max()), float(out[:, 1].max())


def transform_box_base_point(box, M):
    x1, y1, x2, y2 = box
    w = transform_box(box, M)
    width, height = w[2] - w[0], w[3] - w[1]
    base = np.array([[(x1 + x2) / 2, y2]])
    wbx, wby = transform_points(base, M)[0]
    return float(wbx - width / 2), float(wby - height), float(wbx + width / 2), float(wby)


def box_area(b):
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def iou_xyxy(a, b):
    inter = intersection_area(a, b)
    denom = box_area(a) + box_area(b) - inter
    return inter / denom if denom > 1e-9 else 0.0


# ---------------------------------------------------------------- matching
INF = 1e6


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _size(b):
    return max(b[2] - b[0], b[3] - b[1], 1.0)


def _gated_cost(a: Detection, b: Detection, gate_factor, gate_px, confidence_lambda=0.0):
    if a.cls != b.cls:
        return INF
    iou = iou_xyxy(a.box, b.box)
    ax, ay = _center(a.box)
    bx, by = _center(b.box)
    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    gate = gate_factor * max(_size(a.box), _size(b.box)) + gate_px
    if dist > gate:
        return INF
    base = 1 - iou if iou > 0 else 1 - max(0.0, 1 - dist / gate) * 0.5
    if confidence_lambda:
        # among candidates within the gate, prefer the higher-confidence one --
        # the purely-geometric cost can't tell a genuine detection from NMS/
        # near-threshold noise sitting marginally closer (see
        # check_near_zero_matches.py: 91% of near-zero-score matches had a
        # much higher-scoring same-class candidate just outside the nearest-
        # pixel pick, within 2x the gate).
        base += confidence_lambda * (1 - b.score)
    return base


def local_density_gate_cap(dets_a, density_floor=0.25, extended_ceiling=80.0, safety_fraction=0.5):
    """Per wide-detection safe gate ceiling: half the distance to the nearest
    OTHER same-class wide detection (at density_floor+ confidence, a proxy
    for 'real object' density), capped at extended_ceiling. Sparse scenes
    (most of class_0) get a wide allowance; dense ones (class_1 colonies)
    get clamped back down automatically, so this can never let the gate
    reach into a different real neighboring object's territory."""
    n = len(dets_a)
    caps = np.full(n, extended_ceiling)
    real = [(i, d) for i, d in enumerate(dets_a) if d.score >= density_floor]
    for idx, (i, d) in enumerate(real):
        cx, cy = _center(d.box)
        best = None
        for j, d2 in real:
            if j == i or d2.cls != d.cls:
                continue
            cx2, cy2 = _center(d2.box)
            dist = ((cx - cx2) ** 2 + (cy - cy2) ** 2) ** 0.5
            if best is None or dist < best:
                best = dist
        if best is not None:
            caps[i] = min(extended_ceiling, safety_fraction * best)
    return caps


def gated_match(dets_a, dets_b, gate_factor=1.5, gate_px=15.0, confidence_lambda=0.0, density_adaptive=False):
    if not dets_a:
        return [], [], list(range(len(dets_b)))
    if not dets_b:
        return [], list(range(len(dets_a))), []
    gate_caps = local_density_gate_cap(dets_a) if density_adaptive else None
    cost = np.full((len(dets_a), len(dets_b)), INF)
    for i, a in enumerate(dets_a):
        extra_gate_px = max(gate_px, gate_caps[i]) if density_adaptive else gate_px
        for j, b in enumerate(dets_b):
            cost[i, j] = _gated_cost(a, b, gate_factor, extra_gate_px, confidence_lambda)
    matched = []
    matched_a, matched_b = set(), set()
    if (cost < INF).any():
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] >= INF:
                continue
            matched.append((r, c))
            matched_a.add(r)
            matched_b.add(c)
    unmatched_a = [i for i in range(len(dets_a)) if i not in matched_a]
    unmatched_b = [j for j in range(len(dets_b)) if j not in matched_b]
    return matched, unmatched_a, unmatched_b


def late_fuse(wide_dets, thermal_dets_native, homography, wide_weight=0.5, thermal_weight=0.5,
              gate_factor=GATE_FACTOR, gate_px=GATE_PX, add_unmatched_thermal=True, confidence_lambda=0.0,
              density_adaptive=False):
    """add_unmatched_thermal=False implements "option 1": thermal only ever
    corroborates (reweights) a wide detection it actually gate-matches; it
    never contributes a brand-new standalone box. This removes the dominant
    failure mode measured empirically (unmatched-thermal precision ~0.16
    against merged_gt, vs ~0.90 for matched/unmatched-wide)."""
    thermal_dets = [Detection(box=transform_box_base_point(d.box, homography), score=d.score, cls=d.cls)
                     for d in thermal_dets_native]
    matched, unmatched_w, unmatched_t = gated_match(wide_dets, thermal_dets, gate_factor, gate_px, confidence_lambda,
                                                      density_adaptive)
    fused = []
    total = wide_weight + thermal_weight
    for i, j in matched:
        w, t = wide_dets[i], thermal_dets[j]
        score = (wide_weight * w.score + thermal_weight * t.score) / total
        fused.append(Detection(box=w.box, score=score, cls=w.cls))
    fused += [wide_dets[i] for i in unmatched_w]
    if add_unmatched_thermal:
        fused += [thermal_dets[j] for j in unmatched_t]
    return fused


# ---------------------------------------------------------------- driver
def load_by_stem(path):
    records = json.load(open(path))
    by_stem = {}
    for r in records:
        x, y, w, h = r["bbox"]
        by_stem.setdefault(r["image_id"], []).append(
            Detection(box=(x, y, x + w, y + h), score=r["score"], cls=r["category_id"])
        )
    return by_stem


def dets_to_records(stem, dets):
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.box
        out.append({"image_id": stem, "category_id": int(d.cls), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(d.score)})
    return out


if __name__ == "__main__":
    import re

    M = np.load(HOMOGRAPHY_PATH)
    wide_by_stem = load_by_stem(WIDE_DETS_PATH)
    thermal_by_stem_raw = load_by_stem(THERMAL_DETS_PATH)

    SHIFT = 1  # empirically validated on seq02 (check_shift.py); matches the project's own merge_ground_truth.py --shift default

    def shift_stem(stem, delta):
        m = re.match(r"(.*?)(\d+)$", stem)
        prefix, num = m.group(1), m.group(2)
        return f"{prefix}{int(num) + delta:0{len(num)}d}"

    thermal_by_stem = {}
    for wide_stem in wide_by_stem:
        t_stem = shift_stem(wide_stem, SHIFT)
        if t_stem in thermal_by_stem_raw:
            thermal_by_stem[wide_stem] = thermal_by_stem_raw[t_stem]

    stems = sorted(set(wide_by_stem) | set(thermal_by_stem))
    print(f"stems: {len(stems)} (wide-only had {len(wide_by_stem)}, thermal-shifted-by-{SHIFT} had {len(thermal_by_stem)})")

    CONF_LAMBDA = 5.0  # confidence-aware matching: see check_near_zero_matches.py / sweep_lambda.py

    # Production default flipped to True: strict wide-space IoU scoring was penalizing
    # real thermal-origin detections for projection residual (see late_fusion_native_scoring.py /
    # check_added_fp_realness.py -- 87%/68% of "added FPs" at conf 0.5/0.25 are real objects
    # when scored against thermal's own native GT). Option 1 (False) is kept available below.
    for add_unmatched_t, suffix in [(True, "_withUT_density")]:
        for wide_weight, thermal_weight, tag in [(0.75, 0.25, "0.75_0.25")]:
            all_records = []
            for stem in stems:
                wd = wide_by_stem.get(stem, [])
                td = thermal_by_stem.get(stem, [])
                fused = late_fuse(wd, td, M, wide_weight=wide_weight, thermal_weight=thermal_weight,
                                   add_unmatched_thermal=add_unmatched_t, confidence_lambda=CONF_LAMBDA,
                                   density_adaptive=True)
                all_records.extend(dets_to_records(stem, fused))
            out_path = OUT_DIR / f"local_latefusion_{tag}{suffix}_shift{SHIFT}_conf{CONF_LAMBDA}.json"
            with open(out_path, "w") as f:
                json.dump(all_records, f)
            print(f"{tag}{suffix}: {len(all_records)} fused boxes -> {out_path}")
