"""Runs the full benchmark: for every modality, trains and evaluates
all three models (yolov8s, rtdetr-l, frcnn), writing

  benchmark_results/<modality>/<run_name>/detections.json
  benchmark_results/<modality>/<run_name>/metrics.txt

for each. Also writes a single benchmark_results/summary.txt with all
runs' headline numbers side by side for quick comparison.

This is a lot of runs (4 modalities x 3 models = 12 full trainings at
up to cfg.EPOCHS each) -- run `python run_benchmark.py --smoke-test`
first to sanity-check the whole pipeline end to end with 1 epoch per
run before committing to the full sweep.

Pass --eval-only to evaluate already-trained weights without retraining
-- e.g. if training finished on a machine missing an evaluation
dependency (pycocotools) and you now have it installed elsewhere.
evaluate() only reads weights from the deterministic paths train()
writes them to (ultralytics_common.weights_path() /
frcnn_test.frcnn_weights_path()), so it works in a fresh process that
never ran any training itself, as long as the benchmark_results/
folder (with its per-run weights/ subfolders) is present.
"""
import argparse
import traceback
from pathlib import Path

import bench_config as cfg

MODEL_RUNNERS = {
    "yolov8s": lambda modality: __import__("yolo_test").run(modality),
    "rtdetr-l": lambda modality: __import__("rtdetr_test").run(modality),
    "frcnn": lambda modality: __import__("frcnn_test").run(modality),
}

MODEL_EVALUATORS = {
    "yolov8s": lambda modality: __import__("yolo_test").evaluate(modality),
    "rtdetr-l": lambda modality: __import__("rtdetr_test").evaluate(modality),
    "frcnn": lambda modality: __import__("frcnn_test").evaluate(modality),
}


def write_summary(all_metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        header = f"{'modality':<10} {'model':<10} {'mAP50':>8} {'mAP50-95':>10} {'P':>8} {'R':>8}"
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for modality in cfg.MODALITIES:
            for model_name in cfg.MODEL_NAMES:
                m = all_metrics.get((modality, model_name))
                if m is None:
                    f.write(f"{modality:<10} {model_name:<10} {'FAILED':>8}\n")
                    continue
                f.write(
                    f"{modality:<10} {model_name:<10} "
                    f"{m['map50']['overall']:>8.4f} {m['map5095']['overall']:>10.4f} "
                    f"{m['precision']['overall']:>8.4f} {m['recall']['overall']:>8.4f}\n"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true",
                         help="Overrides epochs to 1 and batch to 2, to verify the whole "
                              "pipeline runs end to end before committing to the full sweep.")
    parser.add_argument("--eval-only", action="store_true",
                         help="Skip training; evaluate already-trained weights found on disk.")
    parser.add_argument("--modalities", nargs="+", default=cfg.MODALITIES, choices=cfg.MODALITIES)
    parser.add_argument("--models", nargs="+", default=cfg.MODEL_NAMES, choices=cfg.MODEL_NAMES)
    args = parser.parse_args()

    if args.smoke_test:
        cfg.EPOCHS = 1
        cfg.BATCH_SIZE = 2
        cfg.PATIENCE = 1
        print("SMOKE TEST MODE: epochs=1, batch=2, patience=1\n")

    runners = MODEL_EVALUATORS if args.eval_only else MODEL_RUNNERS

    all_metrics = {}
    for modality in args.modalities:
        for model_name in args.models:
            print(f"\n{'='*60}\n{model_name} / {modality}{' (eval-only)' if args.eval_only else ''}\n{'='*60}")
            try:
                metrics, best_path = runners[model_name](modality)
                all_metrics[(modality, model_name)] = metrics
                print(f"OK -- weights: {best_path}")
            except Exception:
                print(f"FAILED: {model_name}/{modality}")
                traceback.print_exc()

    write_summary(all_metrics, cfg.RESULTS_ROOT / "summary.txt")
    print(f"\nSummary written to {cfg.RESULTS_ROOT / 'summary.txt'}")


if __name__ == "__main__":
    main()
