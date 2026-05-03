"""Generate Grad-CAM++ overlays for the distilled student on representative test images."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.gradcam_viz import render_gradcam
from src.utils import load_config, seed_everything


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    for subset in cfg["subsets"]:
        print(f"\n=== gradcam | {subset} ===")
        render_gradcam(subset, cfg)


if __name__ == "__main__":
    main()
