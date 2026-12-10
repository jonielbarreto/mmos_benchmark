# Late Fusion (geometric, decision-level)

Code for the paper's decision-level fusion of the independently-trained wide and
thermal RT-DETR-l detectors from `../detector_benchmark/`: project thermal
detections into wide coordinates via a fitted homography, gate-match them against
wide detections, and evaluate the fused output against a ground-truth set built
by manually linking wide and thermal annotations of the same physical objects.

No fusion detector is trained here -- both detectors are the plain,
independently-trained `rtdetr-l` checkpoints from `../detector_benchmark/`.
Fusion happens only at inference time, on their output boxes.

## Pipeline

```text
alignment/              Wide <-> Thermal geometric calibration
├── collect_points.py          interactive (OpenCV) point-pair collector
├── point_picker.html          browser-based alternative point-pair collector
├── convert_point_picker_export.py   point_picker.html export -> collect_points.py's points/ layout
├── fit_pooled_homography.py   pools points/*.json into one homography, with
│                               leave-one-pair-out cross-validation first
├── refit_seq02_homography.py  the actual script that produced the shipped
│                               pooled_homography_seq01_seq02.npy (seq01 + seq02
│                               points, leave-one-frame-out validated)
└── geometry.py                 shared geometry: fit_transform, transform_box,
                                  transform_box_base_point, IoU, WIDE_SIZE/THERMAL_SIZE

fusion/
└── local_fusion.py             gated cross-modal matching (class-gated,
                                  size-relative center-distance gate) + the
                                  decision-level fusion itself (pools wide
                                  detections with unmatched-thermal detections)

evaluation/              Ground-truth identity linking + scoring
├── convert_seq02_tracks_to_cvat.py  per-frame track-ID YOLO labels -> CVAT 1.1 XML,
│                                     for manual review/correction in CVAT
├── list_track_ids_seq02.py          lists every track ID per modality with its
│                                     first-appearance frame, to support building
│                                     the manual cross-modal mapping below
└── fair_fusion_evaluation.py        the paper's actual evaluation: links wide
                                       and thermal track IDs into canonical
                                       real-world objects (../../data/late_fusion/
                                       ground_truth_correspondence/), then scores
                                       wide-only vs. fused detections with a single
                                       shared, confidence-ordered claiming pass
                                       across both streams
```

## Why this evaluation looks the way it does

A wide detection and an unmatched-thermal detection of the *same* real object are
not both correct "finds" -- recall should count whether an object was found, not
how many detections landed on it. `fair_fusion_evaluation.py` pools every wide
detection together with every unmatched-thermal detection (sorted by confidence)
and lets each one claim, **at most once**, its real-world object; whichever
detection gets there first claims the TP, and the other becomes a FP. This is
exactly why the cross-modal ground-truth identity has to be established
*manually* (via `evaluation/convert_seq02_tracks_to_cvat.py` +
`list_track_ids_seq02.py` + the correspondence tables they feed into) rather
than re-derived from the homography at evaluation time -- using the same
homography to both project detections *and* decide ground-truth identity would
make the evaluation blind to exactly the projection error it's trying to credit
thermal for recovering from.

Each detection is scored in its own best coordinate space: a wide-origin
detection against the object's wide-space annotation, an unmatched-thermal-origin
detection against the object's *native* thermal-space annotation -- so a
genuinely correct thermal detection isn't penalized for homography residual
error it had nothing to do with.

## Homography scope

**One** homography matrix is fit and applied uniformly to every sequence, not one
per sequence (see `data/late_fusion/homography/`) -- `pooled_homography_seq01_seq02.npy`
is the exact matrix used for every reported late-fusion number, fit from the point
correspondences in `points_seq01/` + `points_seq02/`.

A second matrix, `pooled_homography_seq01_seq03_seq04_seq05.npy`, pools
`points_seq01/` with `points_seq03_04_05/` (converted from the point_picker.html
export `points_seq03_04_05_candidate.json` via `convert_point_picker_export.py`)
and deliberately **excludes seq02** -- useful where you want an alignment fit with
no points from the test sequence at all. It was produced with:

```bash
python convert_point_picker_export.py \
    --export ../../data/late_fusion/homography/points_seq03_04_05_candidate.json \
    --out-points-dir ../../data/late_fusion/homography/points_seq03_04_05
# then, with points_seq01/ and points_seq03_04_05/ merged into one directory:
python fit_pooled_homography.py --points-dir <merged_dir> \
    --out ../../data/late_fusion/homography/pooled_homography_seq01_seq03_seq04_seq05.npy
```

Its leave-one-pair-out reprojection error (22 pairs, 271 points) was mean=18.9px,
median=10.0px, p90=44.1px -- higher and more variable than the seq01+seq02 fit
(most pairs sit under 20px, but two seq03 pairs held out at 42.9px and 75.4px),
consistent with seq03-05 covering different camera poses with fewer points per
pose. **This matrix is not used by `fusion/local_fusion.py`'s default
`HOMOGRAPHY_PATH` and is not behind any reported late-fusion number** -- it's
shipped as a separate artifact for anyone wanting a seq02-free alignment fit.

## Data this code expects but does not ship

- **Detections**: run `../detector_benchmark/rtdetr_test.py` for the `wide` and
  `thermal` modalities; point `local_fusion.py`'s `WIDE_DETS_PATH` /
  `THERMAL_DETS_PATH` at the resulting detection JSONs.
- **Manually-reviewed, track-ID-bearing per-frame GT labels** for seq02 wide and
  thermal, produced via CVAT review of `convert_seq02_tracks_to_cvat.py`'s export
  -- part of the full MMOS annotation set, not this code repo. This is what
  produced the paper's reported numbers; point `fair_fusion_evaluation.py`'s
  `NEW_WIDE_GT_DIR` / `NEW_THERMAL_GT_DIR` at your own copy if you have it.
- **A preliminary (not yet manually reviewed/corrected) version of that same
  seq02 track-ID label set** -- raw per-modality tracker output, same
  `class cx cy w h track_id` YOLO format -- **is** shipped at
  `../data/late_fusion/track_labels_preliminary/{wide,thermal}/seq02/labels/`,
  and is what `NEW_WIDE_GT_DIR` / `NEW_THERMAL_GT_DIR` default to. Because it
  hasn't been through CVAT review, scores computed from it will not exactly
  match the paper's reported numbers.
- The manual cross-modal track-correspondence tables themselves
  (`thermal_to_wide_track_mapping.md` / `wide_to_thermal_track_mapping.md`) **are**
  shipped, under `../data/late_fusion/ground_truth_correspondence/`.
