"""Convert a point_picker.html "Download backup" export (one JSON file holding a
list of {"stem", "points_wide", "points_thermal", "done"} records) into the
per-pair points/{stem}.json directory layout that collect_points.py writes and
fit_pooled_homography.py reads -- so points collected with either tool can be
pooled together.

Usage
-----
    python convert_point_picker_export.py \
        --export "homography_points_seq030405.json" \
        --out-points-dir "points_seq03_04_05"

Frames with fewer than --min-points correspondences (including point_picker's
placeholder "done": true, empty entries for frames nobody needed to click) are
skipped, matching fit_pooled_homography.py's own >=4-point requirement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, type=Path, help="point_picker.html backup JSON (a list of records)")
    ap.add_argument("--out-points-dir", required=True, type=Path)
    ap.add_argument("--min-points", type=int, default=4)
    args = ap.parse_args()

    records = json.loads(args.export.read_text())
    args.out_points_dir.mkdir(parents=True, exist_ok=True)

    n_written = n_skipped = 0
    for rec in records:
        pw, pt = rec.get("points_wide", []), rec.get("points_thermal", [])
        if len(pw) < args.min_points:
            n_skipped += 1
            continue
        out = {"points_wide": pw, "points_thermal": pt}
        (args.out_points_dir / f"{rec['stem']}.json").write_text(json.dumps(out, indent=2))
        n_written += 1

    print(f"{n_written} pair(s) written to {args.out_points_dir}, {n_skipped} skipped "
          f"(fewer than {args.min_points} points)")


if __name__ == "__main__":
    main()
