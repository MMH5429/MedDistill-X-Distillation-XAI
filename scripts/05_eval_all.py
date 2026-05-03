"""Evaluate every (subset, model) cell on the test split; write results/metrics.csv."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate_all
from src.utils import load_config, seed_everything


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    out = evaluate_all(cfg)
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
