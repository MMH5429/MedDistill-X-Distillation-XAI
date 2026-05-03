"""Grad-CAM++ heatmaps for the distilled student. Saves overlay PNGs per subset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import get_dataset, get_info, is_multilabel
from .student import build_student, gradcam_target_layer
from .utils import get_logger, per_subset_paths


def _denormalize(t: torch.Tensor, mean, std) -> np.ndarray:
    """t: (3, H, W) tensor. Returns HxWx3 uint8 array."""
    img = t.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def _select_indices(model, dataset, device, multilabel: bool, k: int) -> list[int]:
    """Pick k=3 test images: 1 confident-correct, 1 confident-wrong, 1 random."""
    n = len(dataset)
    take = min(64, n)
    idxs = np.random.choice(n, size=take, replace=False)
    confident_correct, confident_wrong = None, None
    rng = np.random.default_rng(0)
    random_idx = int(rng.choice(n))

    model.eval()
    with torch.no_grad():
        for i in idxs:
            x, y = dataset[int(i)]
            x_b = x.unsqueeze(0).to(device)
            logits = model(x_b)
            if multilabel:
                p = torch.sigmoid(logits)[0].cpu().numpy()
                pred = (p >= 0.5).astype(int)
                truth = np.asarray(y).astype(int).flatten()
                conf = float(p.max())
                correct = bool((pred == truth).all())
            else:
                p = F.softmax(logits, dim=-1)[0].cpu().numpy()
                pred = int(p.argmax())
                truth = int(np.asarray(y).flatten()[0])
                conf = float(p.max())
                correct = (pred == truth)
            if correct and conf > 0.7 and confident_correct is None:
                confident_correct = int(i)
            if (not correct) and conf > 0.7 and confident_wrong is None:
                confident_wrong = int(i)
            if confident_correct is not None and confident_wrong is not None:
                break

    chosen = []
    for x in (confident_correct, confident_wrong, random_idx):
        if x is not None and x not in chosen:
            chosen.append(x)
    while len(chosen) < k:
        cand = int(np.random.randint(0, n))
        if cand not in chosen:
            chosen.append(cand)
    return chosen[:k]


def render_gradcam(subset: str, cfg: dict) -> list[Path]:
    """Render Grad-CAM++ overlays for the distilled student. Returns list of saved PNG paths."""
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image

    log = get_logger(f"gradcam.{subset}")
    info = get_info(subset)
    multilabel = is_multilabel(subset)
    paths = per_subset_paths(cfg, subset)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"

    ckpt = paths["checkpoint_dir"] / "distill.pt"
    if not ckpt.exists():
        log.warning("no distilled checkpoint; skipping")
        return []

    model = build_student(info["n_classes"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    target_layer = gradcam_target_layer(model)

    test_ds = get_dataset(subset, "test", cfg)
    indices = _select_indices(model, test_ds, device, multilabel,
                              k=cfg["gradcam"]["num_images_per_subset"])

    saved = []
    cam_engine = GradCAMPlusPlus(model=model, target_layers=[target_layer])
    try:
        for rank, idx in enumerate(indices):
            x, y = test_ds[int(idx)]
            x_b = x.unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x_b)
            if multilabel:
                target_class = int(torch.sigmoid(logits)[0].argmax().item())
            else:
                target_class = int(logits.argmax(dim=-1).item())
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            cam = cam_engine(input_tensor=x_b, targets=[ClassifierOutputTarget(target_class)])
            heat = cam[0]
            rgb = _denormalize(x, cfg["imagenet_mean"], cfg["imagenet_std"]).astype(np.float32) / 255.0
            overlay = show_cam_on_image(rgb, heat, use_rgb=True, image_weight=cfg["gradcam"]["alpha"])

            if multilabel:
                truth = np.asarray(y).astype(int).flatten()
                label_str = f"truth=[{','.join(str(int(v)) for v in truth)}] pred_class={target_class}"
            else:
                truth = int(np.asarray(y).flatten()[0])
                label_str = f"truth={truth} pred={target_class}"

            out_path = paths["gradcam_dir"] / f"{subset}_{rank}_{label_str.replace(' ', '_')}.png"
            Image.fromarray(overlay).save(out_path)
            saved.append(out_path)
        log.info(f"saved {len(saved)} Grad-CAM PNGs")
    finally:
        # Free hooks regardless of how we exit
        del cam_engine
    return saved
