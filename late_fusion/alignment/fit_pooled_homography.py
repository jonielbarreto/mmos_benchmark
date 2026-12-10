#!/usr/bin/env python3
"""
Pool point correspondences from every pair you've labeled with collect_points.py into
ONE combined homography (more total points, spread across more scenes, than any single
pair) -- and, more importantly, check whether that's actually justified first via
leave-one-pair-out cross-validation: fit on all pairs except one, measure reprojection
error on the held-out pair's own points. If held-out error is close to each pair's own
in-sample error, the pairs agree on one underlying transform and pooling is sound. If
it's much worse, the pairs are capturing genuinely different camera poses/zoom and
should NOT be pooled into one general homography (see RGBT_ALIGNMENT_ANALYSIS.md on
why a transform must match the regime it's applied to).

Usage
-----
    python fit_pooled_homography.py --points-dir "D:/.../homography_points/train/points"

Add --out to also fit and save ONE final homography from everything pooled:
    python fit_pooled_homography.py --points-dir "..." --out "D:/.../pooled_homography.npy"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import fit_transform, transform_points  # noqa: E402


def load_pairs(points_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for f in sorted(points_dir.glob("*.json")):
        d = json.loads(f.read_text())
        pw = np.array(d["points_wide"], dtype=np.float32)
        pt = np.array(d["points_thermal"], dtype=np.float32)
        if len(pw) >= 4:
            out.append((f.stem, pw, pt))
    return out


def reprojection_error(thermal_pts: np.ndarray, wide_pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    pred = transform_points(thermal_pts, H, "homography")
    return np.linalg.norm(pred - wide_pts, axis=1)


def leave_one_pair_out(pairs: list[tuple[str, np.ndarray, np.ndarray]], ransac_thresh: float) -> None:
    print(f"\n{'pair':<20} {'n_pts':>6} {'in-sample inliers':>18} {'held-out mean err':>18} {'held-out median err':>20}")
    all_errs = []
    for i, (stem_i, pw_i, pt_i) in enumerate(pairs):
        train_wide = np.concatenate([pw for j, (_, pw, _) in enumerate(pairs) if j != i])
        train_thermal = np.concatenate([pt for j, (_, _, pt) in enumerate(pairs) if j != i])
        if len(train_wide) < 4:
            print(f"{stem_i:<20} not enough other pairs to fit against")
            continue
        fit = fit_transform(train_thermal, train_wide, "homography", ransac_thresh_px=ransac_thresh)
        errs = reprojection_error(pt_i, pw_i, fit.matrix)
        all_errs.append(errs)
        print(f"{stem_i:<20} {len(pw_i):>6} {fit.n_inliers}/{fit.n_points:>14} "
              f"{errs.mean():>18.1f} {np.median(errs):>20.1f}")
    if all_errs:
        combined = np.concatenate(all_errs)
        print(f"\nOverall held-out reprojection error (wide-image pixels): "
              f"mean={combined.mean():.1f}  median={np.median(combined):.1f}  "
              f"p90={np.percentile(combined, 90):.1f}")
        print("(for scale: wide image is 1920x1080; compare this to the box sizes you care about)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points-dir", required=True, type=Path, help="the points/ dir collect_points.py wrote to")
    ap.add_argument("--ransac-thresh", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None, help="also fit+save one final pooled homography here (.npy)")
    args = ap.parse_args()

    pairs = load_pairs(args.points_dir)
    if len(pairs) < 2:
        raise SystemExit(f"need at least 2 labeled pairs with >=4 points to do anything useful, found {len(pairs)}")
    print(f"{len(pairs)} labeled pair(s), {sum(len(pw) for _, pw, _ in pairs)} total points")

    leave_one_pair_out(pairs, args.ransac_thresh)

    if args.out:
        all_wide = np.concatenate([pw for _, pw, _ in pairs])
        all_thermal = np.concatenate([pt for _, _, pt in pairs])
        fit = fit_transform(all_thermal, all_wide, "homography", ransac_thresh_px=args.ransac_thresh)
        np.save(args.out, fit.matrix)
        print(f"\nFinal pooled homography ({fit.n_inliers}/{fit.n_points} inliers) saved -> {args.out}")
        print(fit.matrix)


if __name__ == "__main__":
    main()
