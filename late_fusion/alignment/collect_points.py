#!/usr/bin/env python3
"""
Interactive point-pair collector: click matching points in a wide/thermal image pair,
and get one homography per pair, automatically, for as many pairs as you want to label.

For each pair (matched by identical filename in --wide-dir and --thermal-dir, unless
--sample-every / --max-pairs narrows it down): opens the wide image in one window and
the thermal image in another. Click a point in WIDE, then click the matching point in
THERMAL -- that's one correspondence. Keep clicking as many as you like. When you press
Q, the homography for that pair is computed (RANSAC) from everything you clicked, saved,
and the tool moves on to the next pair automatically. Already-labeled pairs are skipped
on a later run, so you can label 2000 pairs across many sessions.

Usage
-----
    python collect_points.py \
        --wide-dir "/path/to/wide/images" \
        --thermal-dir "/path/to/thermal/images" \
        --out "/path/to/homography_points"

Spread clicks across more of the dataset instead of many near-duplicate consecutive
frames -- camera-pose diversity matters more than raw pair count:
    python collect_points.py --wide-dir ... --thermal-dir ... --out ... --sample-every 10

Windows open at a fixed size (--wide-display-width / --thermal-display-width, in
pixels) and must NOT be resized by dragging their borders -- OpenCV does not keep the
mouse callback's reported (x, y) in sync with the actual image pixel once a window is
manually resized, so a drag-resize silently makes your clicks land on the wrong pixel.
If the default windows are too small/large for your screen, re-run with those two
flags set instead of dragging:
    python collect_points.py --wide-dir ... --thermal-dir ... --out ... \
        --wide-display-width 1400 --thermal-display-width 1100

Controls (click precisely -- the window title/top bar says whose turn it is):
    left-click in WIDE, then left-click in THERMAL   : add one point correspondence
    U                                                  : undo the last point (or the
                                                          pending unmatched WIDE click)
    R                                                  : clear all points for this pair
    S                                                  : skip this pair (no homography saved)
    Q                                                  : done with this pair -- compute
                                                          + save the homography, show a
                                                          quick overlay preview, then
                                                          advance to the next pair
    Esc                                                : stop the whole tool (progress
                                                          already saved is kept)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import fit_transform, warp_image  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
WIDE_WIN, THERMAL_WIN = "WIDE  (click here first)", "THERMAL  (click matching point here)"
BAR_H = 30


def find_pairs(wide_dir: Path, thermal_dir: Path) -> list[tuple[str, Path, Path]]:
    wide_files = {p.stem: p for p in wide_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    thermal_files = {p.stem: p for p in thermal_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    common = sorted(set(wide_files) & set(thermal_files))
    wide_only = len(wide_files) - len(common)
    thermal_only = len(thermal_files) - len(common)
    if wide_only or thermal_only:
        print(f"[note] {len(wide_files)} wide / {len(thermal_files)} thermal files found; "
              f"{len(common)} share the same filename and will be used as pairs.")
    return [(stem, wide_files[stem], thermal_files[stem]) for stem in common]


def color_for(i: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(i * 7919 + 17)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def fit_display(img: np.ndarray, target_w: int) -> tuple[np.ndarray, float]:
    scale = target_w / img.shape[1]
    disp = cv2.resize(img, (target_w, int(round(img.shape[0] * scale))))
    return disp, scale


class PairCollector:
    """Collects point correspondences for ONE image pair via two synced windows."""

    def __init__(self, wide_path: Path, thermal_path: Path, wide_disp_w: int, thermal_disp_w: int,
                 existing_points: dict | None = None):
        self.wide_img = cv2.imread(str(wide_path))
        self.thermal_img = cv2.imread(str(thermal_path))
        if self.wide_img is None or self.thermal_img is None:
            raise FileNotFoundError(f"could not read {wide_path} or {thermal_path}")

        self.wide_disp, self.scale_w = fit_display(self.wide_img, wide_disp_w)
        self.thermal_disp, self.scale_t = fit_display(self.thermal_img, thermal_disp_w)

        self.points_wide: list[list[float]] = []
        self.points_thermal: list[list[float]] = []
        if existing_points:
            self.points_wide = [list(p) for p in existing_points.get("points_wide", [])]
            self.points_thermal = [list(p) for p in existing_points.get("points_thermal", [])]
        self.pending_wide: tuple[float, float] | None = None
        self.result: str | None = None  # "done" | "skip" | "quit"

    # -- mouse -----------------------------------------------------------------
    # The displayed window is [status bar; image] stacked vertically (see redraw()),
    # so a raw click's y is in WINDOW space, not image space -- it must have BAR_H
    # subtracted before converting to original-image pixels, or every click lands
    # BAR_H display-pixels "low" relative to what's stored/drawn.
    def on_wide_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        y -= BAR_H
        if y < 0:
            return  # clicked on the status bar itself, not the image
        if self.pending_wide is not None:
            print("  (already have an unmatched WIDE point -- click its THERMAL match, or press U to undo it)")
            return
        self.pending_wide = (x / self.scale_w, y / self.scale_w)
        self.redraw()

    def on_thermal_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        y -= BAR_H
        if y < 0:
            return
        if self.pending_wide is None:
            print("  (click a point in WIDE first)")
            return
        self.points_wide.append(list(self.pending_wide))
        self.points_thermal.append([x / self.scale_t, y / self.scale_t])
        self.pending_wide = None
        print(f"  point {len(self.points_wide)} added "
              f"(wide={self.points_wide[-1]}, thermal={self.points_thermal[-1]})")
        self.redraw()

    # -- drawing -----------------------------------------------------------------
    def _draw_markers(self, disp: np.ndarray, pts: list[list[float]], scale: float) -> np.ndarray:
        out = disp.copy()
        for i, (px, py) in enumerate(pts):
            x = min(max(int(round(px * scale)), 0), out.shape[1] - 1)
            y = min(max(int(round(py * scale)), 0), out.shape[0] - 1)
            col = color_for(i)
            out[y, x] = col  # the exact clicked pixel, not a circle covering it
            cv2.circle(out, (x, y), 1, col, -1)
            cv2.putText(out, str(i), (x + 7, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        return out

    def redraw(self) -> None:
        wide_marked = self._draw_markers(self.wide_disp, self.points_wide, self.scale_w)
        therm_marked = self._draw_markers(self.thermal_disp, self.points_thermal, self.scale_t)
        if self.pending_wide is not None:
            x, y = int(round(self.pending_wide[0] * self.scale_w)), int(round(self.pending_wide[1] * self.scale_w))
            cv2.circle(wide_marked, (x, y), 1, (0, 255, 255), -1)
            cv2.circle(wide_marked, (x, y), 6, (0, 255, 255), 1)  # halo, doesn't cover the point itself
            therm_status = "-> now click the MATCHING point in THERMAL"
        else:
            therm_status = "click a point in WIDE to start the next pair"

        wide_bar = np.zeros((BAR_H, wide_marked.shape[1], 3), dtype=np.uint8)
        cv2.putText(wide_bar, f"{len(self.points_wide)} pts   Q=save+next  S=skip  U=undo  R=reset  Esc=quit",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        therm_bar = np.zeros((BAR_H, therm_marked.shape[1], 3), dtype=np.uint8)
        cv2.putText(therm_bar, therm_status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WIDE_WIN, np.vstack([wide_bar, wide_marked]))
        cv2.imshow(THERMAL_WIN, np.vstack([therm_bar, therm_marked]))

    # -- event loop -----------------------------------------------------------------
    def run(self) -> str:
        cv2.setMouseCallback(WIDE_WIN, self.on_wide_click)
        cv2.setMouseCallback(THERMAL_WIN, self.on_thermal_click)
        self.redraw()
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                if len(self.points_wide) < 4:
                    print(f"  need >=4 points to fit a homography, have {len(self.points_wide)} -- keep clicking, "
                          f"or press S to skip this pair.")
                    continue
                self.result = "done"
                return self.result
            elif key == ord("s"):
                self.result = "skip"
                return self.result
            elif key == ord("u"):
                if self.pending_wide is not None:
                    self.pending_wide = None
                elif self.points_wide:
                    self.points_wide.pop()
                    self.points_thermal.pop()
                self.redraw()
            elif key == ord("r"):
                self.points_wide, self.points_thermal, self.pending_wide = [], [], None
                self.redraw()
            elif key == 27:  # Esc
                self.result = "quit"
                return self.result
            elif (cv2.getWindowProperty(WIDE_WIN, cv2.WND_PROP_VISIBLE) < 1
                  or cv2.getWindowProperty(THERMAL_WIN, cv2.WND_PROP_VISIBLE) < 1):
                self.result = "quit"
                return self.result


def save_points(out_dir: Path, pair_id: str, wide_path: Path, thermal_path: Path,
                 points_wide: list, points_thermal: list) -> Path:
    points_dir = out_dir / "points"
    points_dir.mkdir(parents=True, exist_ok=True)
    path = points_dir / f"{pair_id}.json"
    path.write_text(json.dumps({
        "wide_image": str(wide_path), "thermal_image": str(thermal_path),
        "points_wide": points_wide, "points_thermal": points_thermal,
    }, indent=2))
    return path


def save_homography(out_dir: Path, pair_id: str, H: np.ndarray, n_points: int, n_inliers: int, ransac_thresh: float) -> None:
    homog_dir = out_dir / "homographies"
    homog_dir.mkdir(parents=True, exist_ok=True)
    np.save(homog_dir / f"{pair_id}.npy", H)
    (homog_dir / f"{pair_id}.json").write_text(json.dumps({
        "pair_id": pair_id, "n_points": n_points, "n_inliers": n_inliers,
        "n_outliers": n_points - n_inliers, "ransac_thresh_px": ransac_thresh,
        "matrix": H.tolist(),
    }, indent=2))


def build_preview(wide_img: np.ndarray, thermal_img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Pure image computation (no window/event loop), so it's testable headlessly."""
    warped = warp_image(thermal_img, H, "homography", out_size=(wide_img.shape[1], wide_img.shape[0]))
    mask = (cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 2)[..., None]
    tinted = cv2.applyColorMap(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
    blend = (wide_img.astype(np.float32) * 0.55 + tinted.astype(np.float32) * 0.45)
    return np.where(mask, blend, wide_img.astype(np.float32)).astype(np.uint8)


def show_preview(wide_img: np.ndarray, thermal_img: np.ndarray, H: np.ndarray, display_w: int = 1000) -> None:
    out = build_preview(wide_img, thermal_img, H)
    disp, _ = fit_display(out, display_w)
    bar = np.zeros((BAR_H, disp.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, "preview -- any key to continue to the next pair", (6, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    win = "PREVIEW"
    cv2.imshow(win, np.vstack([bar, disp]))
    cv2.waitKey(0)
    cv2.destroyWindow(win)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wide-dir", required=True, type=Path)
    ap.add_argument("--thermal-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output root (points/ and homographies/ go here)")
    ap.add_argument("--sample-every", type=int, default=1,
                     help="only offer every Nth pair (by sorted filename) -- spreads your clicks across more "
                          "of the dataset instead of near-duplicate consecutive frames")
    ap.add_argument("--max-pairs", type=int, default=None, help="stop after labeling this many NEW pairs this run")
    ap.add_argument("--ransac-thresh", type=float, default=10.0, help="RANSAC inlier threshold in wide pixels")
    ap.add_argument("--wide-display-width", type=int, default=1200,
                     help="window width in pixels for the WIDE image (resize with this flag, not by dragging "
                          "the window -- see module docstring for why)")
    ap.add_argument("--thermal-display-width", type=int, default=1000,
                     help="window width in pixels for the THERMAL image")
    ap.add_argument("--no-preview", action="store_true", help="skip the post-save overlay preview")
    ap.add_argument("--force", action="store_true", help="re-label pairs that already have a saved homography")
    args = ap.parse_args()

    pairs = find_pairs(args.wide_dir, args.thermal_dir)
    if args.sample_every > 1:
        pairs = pairs[::args.sample_every]
    print(f"{len(pairs)} candidate pair(s) after sampling.")

    out_dir = args.out
    homog_dir = out_dir / "homographies"
    points_dir = out_dir / "points"
    already_done = {p.stem for p in homog_dir.glob("*.npy")} if homog_dir.exists() else set()

    # WINDOW_AUTOSIZE on purpose: dragging a WINDOW_NORMAL window to resize it desyncs
    # the mouse callback's reported (x, y) from the actual image pixel it's over (a
    # HighGUI quirk, not something fixable after the fact) -- use --wide-display-width /
    # --thermal-display-width to size the windows instead, never drag their borders.
    cv2.namedWindow(WIDE_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(THERMAL_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WIDE_WIN, 20, 60)
    cv2.moveWindow(THERMAL_WIN, args.wide_display_width + 60, 60)

    n_labeled_this_run, n_skipped = 0, 0
    try:
        for pair_id, wide_path, thermal_path in pairs:
            if pair_id in already_done and not args.force:
                continue
            if args.max_pairs is not None and n_labeled_this_run >= args.max_pairs:
                print(f"\nReached --max-pairs {args.max_pairs} for this run.")
                break

            print(f"\n=== {pair_id} ===  ({wide_path.name} / {thermal_path.name})")
            existing = None
            pts_path = points_dir / f"{pair_id}.json"
            if pts_path.exists():
                existing = json.loads(pts_path.read_text())
                print(f"  resuming {len(existing.get('points_wide', []))} previously-saved point(s)")

            collector = PairCollector(wide_path, thermal_path, args.wide_display_width,
                                       args.thermal_display_width, existing)
            status = collector.run()

            if collector.points_wide:
                save_points(out_dir, pair_id, wide_path, thermal_path, collector.points_wide, collector.points_thermal)

            if status == "quit":
                print("\nStopped. Progress for pairs already finished is saved.")
                break
            if status == "skip":
                n_skipped += 1
                continue

            src = np.array(collector.points_thermal, dtype=np.float32)
            dst = np.array(collector.points_wide, dtype=np.float32)
            fit = fit_transform(src, dst, "homography", ransac_thresh_px=args.ransac_thresh)
            save_homography(out_dir, pair_id, fit.matrix, fit.n_points, fit.n_inliers, args.ransac_thresh)
            print(f"  saved homography: {fit.n_inliers}/{fit.n_points} inliers -> {homog_dir / (pair_id + '.npy')}")
            n_labeled_this_run += 1

            if not args.no_preview:
                show_preview(collector.wide_img, collector.thermal_img, fit.matrix)
    finally:
        cv2.destroyAllWindows()

    print(f"\n{n_labeled_this_run} pair(s) labeled this run, {n_skipped} skipped, "
          f"{len(already_done) + n_labeled_this_run} total done in {out_dir}.")


if __name__ == "__main__":
    main()
