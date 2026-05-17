"""Train the DINOv2 -> subset DatasetRouter on cached teacher features."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.router import DatasetRouter
from src.utils import load_config, per_subset_paths, seed_everything


def _load_split(cfg: dict, subsets: list[str], split: str):
    feats_all, labels_all = [], []
    for i, subset in enumerate(subsets):
        paths = per_subset_paths(cfg, subset)
        feat_p = paths["cache_dir"] / f"features_{split}.pt"
        if not feat_p.exists():
            raise FileNotFoundError(
                f"missing cached features for subset '{subset}' split '{split}': "
                f"{feat_p}. The cache pipeline may still be running — rerun "
                f"scripts/01_cache_teacher.py first."
            )
        f = torch.load(str(feat_p))
        feats_all.append(f)
        labels_all.append(torch.full((f.shape[0],), i, dtype=torch.long))
    return torch.cat(feats_all, 0), torch.cat(labels_all, 0)


@torch.no_grad()
def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 1024) -> float:
    model.eval()
    correct = 0
    n = x.shape[0]
    for i in range(0, n, bs):
        logits = model(x[i:i + bs])
        pred = logits.argmax(dim=-1)
        correct += (pred == y[i:i + bs]).sum().item()
    return correct / n


@torch.no_grad()
def _predict_all(model: nn.Module, x: torch.Tensor, bs: int = 1024) -> torch.Tensor:
    model.eval()
    preds = []
    for i in range(0, x.shape[0], bs):
        preds.append(model(x[i:i + bs]).argmax(dim=-1).cpu())
    return torch.cat(preds, 0)


def _confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def _plot_confusion(cm: np.ndarray, subsets: list[str], out_path: Path) -> None:
    n = len(subsets)
    fig, ax = plt.subplots(figsize=(10, 9))
    row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm = cm / row_sum
    im = ax.imshow(cm_norm, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(subsets, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(subsets, fontsize=8)
    ax.set_xlabel("predicted subset")
    ax.set_ylabel("true subset")
    ax.set_title("DatasetRouter confusion (row-normalized)")
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    subsets = list(cfg["subsets"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[router] device = {device}; subsets = {len(subsets)}")

    print("[router] loading cached features...")
    x_train, y_train = _load_split(cfg, subsets, "train")
    x_val, y_val = _load_split(cfg, subsets, "val")
    print(f"[router] train: {tuple(x_train.shape)}  val: {tuple(x_val.shape)}")

    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)

    ckpt_root = cfg["paths"]["checkpoints"] / "router"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    mapping = {i: s for i, s in enumerate(subsets)}
    with open(ckpt_root / "subset_index.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f, indent=2)

    model = DatasetRouter(in_dim=x_train.shape[1], n_subsets=len(subsets)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    epochs = 20
    bs = 256
    n = x_train.shape[0]
    best_val = -1.0
    best_path = ckpt_root / "router.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            logits = model(x_train[idx])
            loss = crit(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * idx.numel()
        train_acc = _accuracy(model, x_train, y_train)
        val_acc = _accuracy(model, x_val, y_val)
        print(f"[router] epoch {epoch:02d}/{epochs}  loss={total_loss / n:.4f}  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            model.save(best_path)
            print(f"[router]   -> best val_acc={best_val:.4f}, saved {best_path}")

    print(f"[router] best val_acc = {best_val:.4f}")

    print("[router] building confusion matrix on val split...")
    best = DatasetRouter.load(best_path, device=device)
    val_preds = _predict_all(best, x_val)
    cm = _confusion_matrix(y_val.cpu(), val_preds, len(subsets))
    out_png = cfg["paths"]["results"] / "router_confusion.png"
    _plot_confusion(cm, subsets, out_png)
    print(f"[router] saved confusion matrix -> {out_png}")


if __name__ == "__main__":
    main()
