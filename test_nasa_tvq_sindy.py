"""
Evaluate a saved NASA TVQ + SINDy checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nasa_tvq_sindy import (
    add_rul_columns,
    build_windows,
    evaluate_model,
    find_cmapss_zip,
    load_checkpoint,
    read_cmapss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test NASA C-MAPSS TVQ + SINDy checkpoint.")
    parser.add_argument("--checkpoint", default="nasa_tvq_sindy_results/checkpoint.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--subset", default=None, choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--output", default="nasa_tvq_sindy_results/test_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preprocessor, xi, regressor, config = load_checkpoint(args.checkpoint)
    data_root = args.data_root or config.get("data_root", "NASA_data")
    subset = args.subset or config.get("subset", "FD001")
    window_size = int(config.get("window_size", 30))
    stride = int(config.get("stride", 5))
    degree = int(config.get("degree", 2))
    max_rul = float(config.get("max_rul", 125.0))

    zip_path = find_cmapss_zip(data_root)
    train_df, test_df, test_final_rul = read_cmapss(zip_path, subset)
    _, test_df = add_rul_columns(train_df, test_df, test_final_rul, max_rul=max_rul)
    test_windows = build_windows(
        test_df,
        preprocessor,
        split="test",
        window_size=window_size,
        stride=stride,
        last_only=True,
    )
    metrics, predictions = evaluate_model(
        test_windows,
        xi,
        regressor,
        degree=degree,
        max_rul=max_rul,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    payload = {
        "checkpoint": args.checkpoint,
        "subset": subset,
        "test_units": len(test_windows),
        **metrics,
    }
    (out / "test_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
