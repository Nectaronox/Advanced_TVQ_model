"""
Train the same active-learning minor AI with random query selection.

This is a thin wrapper around train_minor_ai_tvq.py so random selection is easy
to run and compare against TVQ.
"""
from __future__ import annotations

import sys

from train_minor_ai_tvq import main


def has_option(name: str) -> bool:
    return any(arg == name or arg.startswith(name + "=") for arg in sys.argv[1:])


if __name__ == "__main__":
    if not has_option("--policy"):
        sys.argv.extend(["--policy", "random"])
    if not has_option("--output"):
        sys.argv.extend(["--output", "minor_ai_results_random"])
    main()
