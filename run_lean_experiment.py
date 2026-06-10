"""Run the Lean TVQ toy experiment and record a small result table."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LEAN_DIR = ROOT / "TruthVerifier"


def run_command(
    args: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def parse_key_values(output: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in output.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def lean_run_env() -> dict[str, str]:
    env = os.environ.copy()
    lib_path = str(LEAN_DIR / ".lake" / "build" / "lib")
    old_lean_path = env.get("LEAN_PATH")
    env["LEAN_PATH"] = (
        lib_path if not old_lean_path else lib_path + os.pathsep + old_lean_path
    )
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "lean_experiment_results",
        help="Directory for CSV and stdout artifacts.",
    )
    args = parser.parse_args()

    output_dir = args.output
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    build = run_command(["lake", "build"], LEAN_DIR)
    lean_run = run_command(
        ["lean", "--run", "ExperimentMain.lean"],
        LEAN_DIR,
        env=lean_run_env(),
    )

    stdout_path = output_dir / "lean_experiment_stdout.txt"
    stdout_path.write_text(
        "[lake build]\n"
        + build.stdout
        + "\n[LEAN_PATH=.lake\\build\\lib lean --run ExperimentMain.lean]\n"
        + lean_run.stdout,
        encoding="utf-8",
    )

    values = parse_key_values(lean_run.stdout)
    rows = [
        ("build_status", "success" if build.returncode == 0 else "failure"),
        ("lean_run_status", "success" if lean_run.returncode == 0 else "failure"),
        ("selected_query", values.get("selected_query", "")),
        ("selected_score", values.get("selected_score", "")),
        ("initial_candidates", values.get("initial_candidates", "")),
        ("after_low_amplitude", values.get("after_low_amplitude", "")),
        ("after_selected_query", values.get("after_selected_query", "")),
        ("after_decay_probe", values.get("after_decay_probe", "")),
        ("checked_theorems", values.get("checked_theorems", "")),
        ("stdout_log", str(stdout_path)),
    ]

    csv_path = output_dir / "lean_experiment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)

    print(f"wrote {csv_path}")
    print(f"wrote {stdout_path}")

    if build.returncode != 0 or lean_run.returncode != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
