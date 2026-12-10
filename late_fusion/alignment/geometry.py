"""IoU, and fitting/applying a 2D geometric transform from thermal pixel space to wide pixel space."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

Method = Literal["naive_resize", "similarity", "affine", "homography"]

THERMAL_SIZE = (640, 512)   # (W, H)
WIDE_SIZE = (1920, 1080)


Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def box_area(b: Box) -> float:
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def iou_xyxy(a: Box, b: Box) -> float:
    inter = intersection_area(a, b)
    denom = box_area(a) + box_area(b) - inter
    return inter / denom if denom > 1e-9 else 0.0


def is_truncated(box: Box, img_w: float, img_h: float, margin_px: float = 3.0) -> bool:
    """Does this box touch the edge of its own image -- i.e. is the detector's FOV
    plausibly clipping the real object, rather than the object's true extent ending
    there? Used to flag thermal boxes that can structurally only see part of an
    object the wider-FOV wide camera sees in full (see evaluate.alignment_score)."""
    x1, y1, x2, y2 = box
    return x1 <= margin_px or y1 <= margin_px or x2 >= img_w - margin_px or y2 >= img_h - margin_px


@dataclass
class FitResult:
    method: Method
    matrix: np.ndarray            # 2x3 (affine/similarity/naive_resize) or 3x3 (homography)
    inlier_mask: np.ndarray        # bool, over the points passed in
    n_points: int
    n_inliers: int
    n_outliers: int


def naive_resize_matrix(
    thermal_size: tuple[int, int] = THERMAL_SIZE, wide_size: tuple[int, int] = WIDE_SIZE
) -> np.ndarray:
    """The 'no alignment estimated' baseline: stretch the full thermal frame to fill the
    full wide frame, independently per axis. This is what you get for free from the two
    image resolutions alone, with no use of the ID mapping at all -- the natural
    pre-alignment comparison point."""
    tw, th = thermal_size
    ww, wh = wide_size
    sx, sy = ww / tw, wh / th
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0]], dtype=np.float64)


def fit_transform(
    src_pts: np.ndarray, dst_pts: np.ndarray, method: Method, ransac_thresh_px: float = 15.0
) -> FitResult:
    """src_pts/dst_pts: (N,2) float32, thermal-space and wide-space points (box centers).

    RANSAC is essential here, not optional: a handful of correspondences come from a
    genuinely ambiguous or mistracked ID (see id_mapping.duplicate_wide_targets) even
    after those are filtered out, plus ordinary annotation/localization noise. Without
    outlier rejection a few bad pairs would visibly skew a least-squares fit.
    """
    src = np.asarray(src_pts, dtype=np.float32)
    dst = np.asarray(dst_pts, dtype=np.float32)
    n = len(src)
    if n < 3:
        raise ValueError(f"need >=3 correspondences to fit a transform, got {n}")

    if method == "naive_resize":
        M = naive_resize_matrix()
        return FitResult(method, M, np.ones(n, dtype=bool), n, n, 0)
    elif method == "similarity":
        M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px)
    elif method == "affine":
        M, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px)
    elif method == "homography":
        M, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px)
    else:
        raise ValueError(f"unknown method {method!r}")

    if M is None:
        raise RuntimeError(f"{method} fit failed (degenerate correspondences?)")
    mask = mask.ravel().astype(bool)
    return FitResult(method, M, mask, n, int(mask.sum()), int((~mask).sum()))


def transform_points(points: np.ndarray, M: np.ndarray, method: Method) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if method == "homography":
        h = np.hstack([pts, np.ones((len(pts), 1))])
        out = (M @ h.T).T
        return out[:, :2] / out[:, 2:3]
    else:
        h = np.hstack([pts, np.ones((len(pts), 1))])
        return (M @ h.T).T


def transform_box(box: tuple[float, float, float, float], M: np.ndarray, method: Method) -> tuple[float, float, float, float]:
    """Transform a box by mapping its 4 corners and taking their axis-aligned enclosing
    box. Correct for affine/similarity (rotation+shear) and homography (perspective);
    transforming only the center and rescaling would silently ignore any rotation/shear
    the fit picked up."""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    out = transform_points(corners, M, method)
    return float(out[:, 0].min()), float(out[:, 1].min()), float(out[:, 0].max()), float(out[:, 1].max())


def transform_box_base_point(
    box: tuple[float, float, float, float], M: np.ndarray, method: Method,
) -> tuple[float, float, float, float]:
    """Like transform_box, but anchored on the box's BASE point (bottom-center) rather
    than its corner-derived center. A fitted homography (or any single rigid/affine fit)
    is only exact for points that actually lie on the plane it was calibrated against --
    here, the water surface. A vessel's waterline sits on that plane; the rest of its
    hull/superstructure sits above it and warps with parallax error that grows with the
    object's real-world height and the cameras' baseline -- exactly the project's
    documented failure mode (good alignment on close/large objects, degrading toward
    IoU 0 on small/distant ones). Box SIZE still comes from the ordinary corner-based
    warp (a reasonable local-scale estimate); only the box's POSITION is re-anchored so
    its own base point lands exactly where the base point warps to, which is the most
    reliable single point available for a floating object."""
    x1, y1, x2, y2 = box
    w = transform_box(box, M, method)
    width, height = w[2] - w[0], w[3] - w[1]
    base = np.array([[(x1 + x2) / 2, y2]])
    wbx, wby = transform_points(base, M, method)[0]
    return float(wbx - width / 2), float(wby - height), float(wbx + width / 2), float(wby)


def warp_image(img: np.ndarray, M: np.ndarray, method: Method, out_size: tuple[int, int] = WIDE_SIZE) -> np.ndarray:
    """Warp a thermal image into the wide image's pixel frame. out_size: (W, H)."""
    if method == "homography":
        return cv2.warpPerspective(img, M, out_size)
    return cv2.warpAffine(img, M, out_size)
