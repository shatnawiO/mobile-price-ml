import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mobile_price.config import Config
from mobile_price.gate import evaluate_promotion_gate, load_existing_metrics, write_promotion_report
from mobile_price.predict import predict_file
from mobile_price.train import run_training


def build_parser():
    parser = argparse.ArgumentParser(description="Mobile price classification pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="compare models, tune, log to MLflow, gate, and save the best one")
    p = sub.add_parser("predict", help="predict a CSV with the saved model")
    p.add_argument("--input", default=None)
    p.add_argument("--output", default=None)
    sub.add_parser("gate", help="evaluate the promotion gate against saved metrics")
    s = sub.add_parser("serve", help="start the FastAPI prediction server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("all", help="train then predict on test.csv")
    return parser


def main():
    args = build_parser().parse_args()
    cfg = Config()
    if args.command == "train":
        run_training(cfg)
    elif args.command == "predict":
        result = predict_file(args.input, args.output, cfg)
        print(result.head())
        print(f"Saved predictions ({len(result)} rows)")
    elif args.command == "gate":
        metrics = load_existing_metrics(cfg)
        if not metrics:
            print(f"No metrics found at {cfg.metrics_path}", file=sys.stderr)
            sys.exit(1)
        report = evaluate_promotion_gate(metrics, cfg)
        write_promotion_report(report, cfg)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            sys.exit(1)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("mobile_price.api:app", host=args.host, port=args.port)
    elif args.command == "all":
        run_training(cfg)
        result = predict_file(cfg=cfg)
        print(f"Saved predictions ({len(result)} rows) to {cfg.predictions_path}")


if __name__ == "__main__":
    main()
