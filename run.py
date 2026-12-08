"""Unified CLI entrypoint for Pet Foreground Segmentation with Trimap Labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.audit import run_audit, run_prepare
from src.evaluate import run_evaluate_holdout, run_evaluate_validation
from src.predict import run_predict, run_predict_verification
from src.self_test import run_self_tests
from src.train import run_train
from src.utils import load_yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pet Foreground Segmentation with Trimap Labels CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit raw images, trimaps, metadata, and duplicates")
    p_audit.add_argument("--config", required=True, help="Path to YAML config")

    p_prep = sub.add_parser("prepare", help="Create deterministic splits.csv and prepared masks")
    p_prep.add_argument("--config", required=True, help="Path to YAML config")

    p_selftest = sub.add_parser("self-test", help="Run project unit checks (remap, padding, ignore loss)")
    p_selftest.add_argument("--config", default="configs/project.yaml", help="Path to YAML config")

    p_train = sub.add_parser("train", help="Train baseline or variant model (or smoke test)")
    p_train.add_argument("--config", required=True, help="Path to YAML config")
    p_train.add_argument("--experiment", required=True, choices=["baseline", "variant"])
    p_train.add_argument("--run-id", required=True, help="Run identifier under outputs/artifacts/runs/")
    p_train.add_argument("--smoke-test", action="store_true", help="Run fast smoke test")
    p_train.add_argument("--resume", action="store_true", help="Resume from last.pt if available")

    p_eval = sub.add_parser("evaluate", help="Evaluate on validation or holdout split")
    p_eval.add_argument("--config", default="configs/project.yaml", help="Path to YAML config")
    p_eval.add_argument("--phase", required=True, choices=["validation", "holdout"])
    p_eval.add_argument("--runs", nargs="+", help="Run IDs to evaluate (validation phase)")
    p_eval.add_argument("--protocol", help="Path to frozen protocol.json (holdout phase)")

    p_pred = sub.add_parser("predict", help="Run inference on single image or directory")
    p_pred.add_argument("--protocol", required=True, help="Path to frozen protocol.json")
    p_pred.add_argument("--input", required=True, help="Input image file or directory")
    p_pred.add_argument("--output", required=True, help="Output directory")

    p_vpred = sub.add_parser("verify-predict", help="Run full CLI inference verification suite")
    p_vpred.add_argument("--protocol", required=True, help="Path to frozen protocol.json")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "audit":
        cfg = load_yaml(args.config)
        summary = run_audit(cfg)
        print(json.dumps(summary["raw_inventory"], indent=2))
        print(json.dumps(summary["official_distribution"]["split_counts"], indent=2))
        return 0

    if args.command == "prepare":
        cfg = load_yaml(args.config)
        summary = run_prepare(cfg)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "self-test":
        res = run_self_tests()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "train":
        cfg = load_yaml(args.config)
        meta = run_train(
            cfg,
            experiment=args.experiment,
            run_id=args.run_id,
            smoke_test=bool(args.smoke_test),
            resume=bool(args.resume),
        )
        print(json.dumps({k: meta[k] for k in ("run_id", "experiment", "best_epoch", "best_val_iou", "total_seconds")}, indent=2))
        return 0

    if args.command == "evaluate":
        cfg = load_yaml(args.config)
        if args.phase == "validation":
            if not args.runs:
                parser.error("--runs is required for --phase validation")
            proto = run_evaluate_validation(cfg, args.runs)
            print(json.dumps({
                "selected_run_id": proto["selected_run_id"],
                "selected_experiment": proto["selected_experiment"],
                "threshold": proto["threshold"],
                "comparators": proto["comparators"],
            }, indent=2))
            return 0
        else:
            if not args.protocol:
                parser.error("--protocol is required for --phase holdout")
            res = run_evaluate_holdout(cfg, args.protocol)
            print(json.dumps({k: v["metrics"] for k, v in res.items()}, indent=2))
            return 0

    if args.command == "predict":
        code, _ = run_predict(args.protocol, args.input, args.output)
        return code

    if args.command == "verify-predict":
        recs = run_predict_verification(args.protocol)
        print(json.dumps(recs, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
