"""
Train/evaluate TVQ + SINDy on NASA C-MAPSS turbofan data.

Example:
    .\\.venv\\Scripts\\python.exe train_nasa_tvq_sindy.py --subset FD001 --rounds 3
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from nasa_tvq_sindy import (
    CMAPSSVerifier,
    add_rul_columns,
    build_windows,
    evaluate_model,
    find_cmapss_zip,
    fit_preprocessor,
    fit_rul_regressor,
    fit_sindy_or_zero,
    load_checkpoint,
    read_cmapss,
    save_checkpoint,
    select_query_batch,
    write_sindy_equations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NASA C-MAPSS TVQ + SINDy model.")
    parser.add_argument("--data-root", default="NASA_data")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--output", default="nasa_tvq_sindy_results")
    parser.add_argument(
        "--policy",
        default="tvq_sindy_rul",
        choices=["tvq_sindy_rul", "tvq_sindy", "random", "fisher", "disagreement"],
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--initial-windows", type=int, default=24)
    parser.add_argument("--query-size", type=int, default=24)
    parser.add_argument("--score-pool-size", type=int, default=1200)
    parser.add_argument("--max-candidate-windows", type=int, default=4000)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--latent-dim", type=int, default=3)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--sindy-threshold", type=float, default=0.06)
    parser.add_argument("--sindy-ridge", type=float, default=1e-4)
    parser.add_argument("--rul-ridge", type=float, default=5.0)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--max-rul", type=float, default=125.0)
    return parser.parse_args()


def choose_initial(records, n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    if n >= len(records):
        return [record.qid for record in records]
    by_unit: dict[int, list] = {}
    for record in records:
        by_unit.setdefault(record.unit, []).append(record)
    selected = []
    for unit in sorted(by_unit):
        if len(selected) >= n:
            break
        selected.append(rng.choice(by_unit[unit]).qid)
    remaining_needed = n - len(selected)
    if remaining_needed > 0:
        selected_set = set(selected)
        rest = [record.qid for record in records if record.qid not in selected_set]
        selected.extend(rng.choice(rest, size=min(remaining_needed, len(rest)), replace=False).tolist())
    rng.shuffle(selected)
    return list(map(str, selected[:n]))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    zip_path = find_cmapss_zip(args.data_root)
    train_df, test_df, test_final_rul = read_cmapss(zip_path, args.subset)
    train_df, test_df = add_rul_columns(train_df, test_df, test_final_rul, max_rul=args.max_rul)
    preprocessor = fit_preprocessor(train_df, latent_dim=args.latent_dim)
    train_windows = build_windows(
        train_df,
        preprocessor,
        split="train",
        window_size=args.window_size,
        stride=args.stride,
        last_only=False,
        max_windows=args.max_candidate_windows,
        seed=args.seed,
    )
    test_windows = build_windows(
        test_df,
        preprocessor,
        split="test",
        window_size=args.window_size,
        stride=args.stride,
        last_only=True,
        max_windows=0,
        seed=args.seed,
    )
    verifier = CMAPSSVerifier(train_windows)
    record_by_qid = {record.qid: record for record in train_windows}
    candidate_qids = set(record_by_qid)
    verified_records = []

    for qid in choose_initial(train_windows, args.initial_windows, args.seed):
        result = verifier.query(qid)
        candidate_qids.discard(qid)
        if result.accepted and result.record is not None:
            verified_records.append(result.record)

    history = []
    all_query_rows = []
    final_xi = None
    final_regressor = None
    final_predictions = pd.DataFrame()

    print(f"Dataset: {args.subset} train_windows={len(train_windows)} test_units={len(test_windows)}")
    print(f"Verifier initial accepted windows: {len(verified_records)}")
    print(f"Policy: {args.policy}")

    for round_idx in range(args.rounds + 1):
        xi = fit_sindy_or_zero(
            verified_records,
            latent_dim=preprocessor.latent_dim,
            threshold=args.sindy_threshold,
            ridge=args.sindy_ridge,
            degree=args.degree,
        )
        regressor = fit_rul_regressor(
            verified_records,
            xi,
            degree=args.degree,
            ridge=args.rul_ridge,
        )
        metrics, predictions = evaluate_model(
            test_windows,
            xi,
            regressor,
            degree=args.degree,
            max_rul=args.max_rul,
        )
        row = {
            "round": round_idx,
            "policy": args.policy,
            "verified_windows": len(verified_records),
            "remaining_candidates": len(candidate_qids),
            "sindy_active_terms": int(np.sum(np.abs(xi) > args.sindy_threshold)),
            **metrics,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        write_sindy_equations(
            output / "sindy_equations.txt",
            xi,
            latent_dim=preprocessor.latent_dim,
            degree=args.degree,
            tol=args.sindy_threshold,
        )
        final_xi = xi
        final_regressor = regressor
        final_predictions = predictions

        print(
            f"round={round_idx:02d} verified={len(verified_records):04d} "
            f"rmse={metrics['rmse']:.3f} mae={metrics['mae']:.3f} "
            f"terms={row['sindy_active_terms']}"
        )
        if round_idx == args.rounds or not candidate_qids:
            break

        candidates = [record_by_qid[qid] for qid in candidate_qids]
        selected_qids, query_df = select_query_batch(
            policy=args.policy,
            verified=verified_records,
            candidates=candidates,
            target_records=test_windows,
            xi=xi,
            regressor=regressor,
            query_size=args.query_size,
            threshold=args.sindy_threshold,
            ridge=args.sindy_ridge,
            rul_ridge=args.rul_ridge,
            degree=args.degree,
            sigma=args.sigma,
            rng=rng,
            score_pool_size=args.score_pool_size,
        )
        query_df["round"] = round_idx
        for qid in selected_qids:
            result = verifier.query(qid)
            candidate_qids.discard(qid)
            if result.accepted and result.record is not None:
                verified_records.append(result.record)
        if not query_df.empty:
            all_query_rows.append(query_df)
            pd.concat(all_query_rows, ignore_index=True).to_csv(output / "query_log.csv", index=False)
        pd.DataFrame(verifier.log).to_csv(output / "verifier_log.csv", index=False)

    config = vars(args) | {
        "zip_path": str(zip_path),
        "train_windows": len(train_windows),
        "test_windows": len(test_windows),
        "preprocessor": preprocessor.to_dict(),
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {
        "subset": args.subset,
        "policy": args.policy,
        "final_verified_windows": len(verified_records),
        "final_rmse": history[-1]["rmse"],
        "final_mae": history[-1]["mae"],
        "final_nasa_score": history[-1]["nasa_score"],
        "checkpoint": str(output / "checkpoint.json"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(verifier.log).to_csv(output / "verifier_log.csv", index=False)
    final_predictions.to_csv(output / "test_predictions.csv", index=False)
    if final_xi is not None and final_regressor is not None:
        save_checkpoint(
            output / "checkpoint.json",
            preprocessor,
            final_xi,
            final_regressor,
            config,
        )
    print("Done.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
