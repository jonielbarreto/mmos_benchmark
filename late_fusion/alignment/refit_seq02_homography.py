"""Convert the newly-collected seq02 correspondence points (pulled from the
artifact db) into the same points/{stem}.json schema collect_points.py uses,
then compare:
  (a) the OLD homography (fit only on 5 seq01 train frames, 98 pts) applied
      to seq02 -- i.e. what every fusion number this session has used so far
      was actually built on;
  (b) a NEW homography fit directly on the seq02 points;
  (c) a POOLED homography fit on seq01 + seq02 together;
all evaluated the same way: residual (px) on held-out frames via
leave-one-frame-out, not training residual, since that's what actually
predicts whether this helps the real (held-out) evaluation set.
"""
import json
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HOMOGRAPHY_DATA_DIR = REPO_ROOT / "data" / "late_fusion" / "homography"

# Raw seq02 point correspondences, as collected via point_picker.html -- shipped
# in this repo.
RAW_DIR = HOMOGRAPHY_DATA_DIR / "points_seq02"
# seq01 point correspondences (collect_points.py schema) -- shipped in this repo.
SEQ01_POINTS_DIR = HOMOGRAPHY_DATA_DIR / "points_seq01"
# An earlier seq01-only fit, used for the (a) comparison below -- not shipped
# (superseded by the pooled fit this script produces). Leave unset to skip (a).
OLD_HOMOGRAPHY = None
# Where to write the seq02 points in collect_points.py's enriched schema
# (adds wide_image/thermal_image paths) -- an output directory of your choosing.
OUT_POINTS_DIR = Path(r"/path/to/output/points")
# Source images, only used to record their paths alongside the converted points.
WIDE_IMAGES = Path(r"/path/to/mmos_benchmark/wide/test/images")
THERMAL_IMAGES = Path(r"/path/to/mmos_benchmark/thermal/test/images")

OUT_POINTS_DIR.mkdir(parents=True, exist_ok=True)

# ---- load seq02 points, write collect_points.py-schema files ----
seq02_frames = []  # list of (stem, wide_pts[n,2], therm_pts[n,2])
for p in sorted(RAW_DIR.glob("*.json")):
    data = json.loads(p.read_text())
    stem = p.stem
    pw = data.get("points_wide", [])
    pt = data.get("points_thermal", [])
    out = {
        "wide_image": str(WIDE_IMAGES / f"{stem}.jpg"),
        "thermal_image": str(THERMAL_IMAGES / f"{stem}.jpg"),
        "points_wide": pw,
        "points_thermal": pt,
    }
    (OUT_POINTS_DIR / f"{stem}.json").write_text(json.dumps(out, indent=2))
    if len(pw) >= 1:
        seq02_frames.append((stem, np.array(pw, dtype=np.float64), np.array(pt, dtype=np.float64)))

n_total_seq02 = sum(len(f[1]) for f in seq02_frames)
print(f"seq02: {len(seq02_frames)} frames with >=1 point, {n_total_seq02} points total")
for stem, pw, pt in seq02_frames:
    print(f"  {stem}: {len(pw)} pts")

# ---- load seq01 points (the original 98, for the pooled fit) ----
seq01_frames = []
for p in sorted(SEQ01_POINTS_DIR.glob("*.json")):
    d = json.loads(p.read_text())
    pw = np.array(d["points_wide"], dtype=np.float64)
    pt = np.array(d["points_thermal"], dtype=np.float64)
    seq01_frames.append((p.stem, pw, pt))
n_seq01 = sum(len(f[1]) for f in seq01_frames)
print(f"\nseq01 (original): {len(seq01_frames)} frames, {n_seq01} points total")


def project(pts_thermal, H):
    h = np.hstack([pts_thermal, np.ones((len(pts_thermal), 1))])
    out = (H @ h.T).T
    return out[:, :2] / out[:, 2:3]


def residuals(wide_pts, therm_pts, H):
    proj = project(therm_pts, H)
    return np.linalg.norm(proj - wide_pts, axis=1)


# ---- (a) OLD homography (seq01-only) applied to ALL seq02 points ----
if OLD_HOMOGRAPHY is not None:
    H_old = np.load(OLD_HOMOGRAPHY)
    all_seq02_wide = np.concatenate([f[1] for f in seq02_frames])
    all_seq02_therm = np.concatenate([f[2] for f in seq02_frames])
    resid_old_on_seq02 = residuals(all_seq02_wide, all_seq02_therm, H_old)
    print(f"\n(a) OLD (seq01-only) homography applied to seq02's {len(all_seq02_wide)} new points:")
    print(f"    mean={resid_old_on_seq02.mean():.1f}px  median={np.median(resid_old_on_seq02):.1f}px  "
          f"max={resid_old_on_seq02.max():.1f}px  %>50px={100*(resid_old_on_seq02>50).mean():.1f}%")
else:
    print("\n(a) skipped -- OLD_HOMOGRAPHY not set")

# ---- (b) NEW seq02-only homography: leave-one-frame-out evaluation ----
usable = [f for f in seq02_frames if len(f[1]) >= 4]
print(f"\n(b) NEW seq02-only homography, leave-one-frame-out over {len(usable)} frames with >=4 pts each:")
loo_resid = []
for i, (held_stem, held_wide, held_therm) in enumerate(usable):
    train_wide = np.concatenate([f[1] for j, f in enumerate(usable) if j != i])
    train_therm = np.concatenate([f[2] for j, f in enumerate(usable) if j != i])
    H, mask = cv2.findHomography(train_therm.astype(np.float32), train_wide.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=15.0)
    if H is None:
        print(f"    {held_stem}: fit failed")
        continue
    r = residuals(held_wide, held_therm, H)
    loo_resid.append(r)
    print(f"    held out {held_stem} ({len(held_wide)} pts): mean={r.mean():.1f}px median={np.median(r):.1f}px")
loo_resid_all = np.concatenate(loo_resid)
print(f"  TOTAL leave-one-out: mean={loo_resid_all.mean():.1f}px  median={np.median(loo_resid_all):.1f}px  "
      f"max={loo_resid_all.max():.1f}px  %>50px={100*(loo_resid_all>50).mean():.1f}%  n={len(loo_resid_all)}")

# ---- (c) POOLED (seq01+seq02) homography fit on everything, leave-one-SEQ02-frame-out ----
print(f"\n(c) POOLED (seq01 + seq02) homography, leave-one-seq02-frame-out (seq01 always in training):")
seq01_wide_all = np.concatenate([f[1] for f in seq01_frames])
seq01_therm_all = np.concatenate([f[2] for f in seq01_frames])
loo_resid_pooled = []
for i, (held_stem, held_wide, held_therm) in enumerate(usable):
    train_wide = np.concatenate([seq01_wide_all] + [f[1] for j, f in enumerate(usable) if j != i])
    train_therm = np.concatenate([seq01_therm_all] + [f[2] for j, f in enumerate(usable) if j != i])
    H, mask = cv2.findHomography(train_therm.astype(np.float32), train_wide.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=15.0)
    if H is None:
        continue
    r = residuals(held_wide, held_therm, H)
    loo_resid_pooled.append(r)
    print(f"    held out {held_stem} ({len(held_wide)} pts): mean={r.mean():.1f}px median={np.median(r):.1f}px")
loo_resid_pooled_all = np.concatenate(loo_resid_pooled)
print(f"  TOTAL leave-one-out: mean={loo_resid_pooled_all.mean():.1f}px  median={np.median(loo_resid_pooled_all):.1f}px  "
      f"max={loo_resid_pooled_all.max():.1f}px  %>50px={100*(loo_resid_pooled_all>50).mean():.1f}%  n={len(loo_resid_pooled_all)}")

# ---- final homography to actually ship: fit on ALL seq02 points (+ seq01), no held-out ----
final_wide = np.concatenate([seq01_wide_all] + [f[1] for f in seq02_frames])
final_therm = np.concatenate([seq01_therm_all] + [f[2] for f in seq02_frames])
H_final, mask_final = cv2.findHomography(final_therm.astype(np.float32), final_wide.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=15.0)
n_inliers = int(mask_final.sum())
print(f"\nFinal pooled fit (all seq01+seq02 points, {len(final_wide)} total): {n_inliers}/{len(final_wide)} RANSAC inliers")
# NOTE: this is the exact fit already shipped at
# data/late_fusion/homography/pooled_homography_seq01_seq02.npy -- running this
# script just reproduces it from the points above. Writing to a different path
# by default so a re-run doesn't silently overwrite the shipped file.
OUT_HOMOGRAPHY = Path(r"/path/to/output/pooled_homography_seq01_seq02.npy")
np.save(OUT_HOMOGRAPHY, H_final)
print(f"saved: {OUT_HOMOGRAPHY}")
