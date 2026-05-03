"""Evaluation: load best checkpoints, run on official test split, write metrics.csv."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import get_info, get_loader, is_multilabel
from .student import build_student
from .teacher import LinearHead
from .utils import get_logger, per_subset_paths


def _eval_logits(model, loader, device, multilabel: bool):
    """Return (true_labels_np, scores_np) for the test split."""
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            all_logits.append(logits.cpu())
            all_y.append(y.cpu())
    logits = torch.cat(all_logits, 0)
    y = torch.cat(all_y, 0)
    if multilabel:
        scores = torch.sigmoid(logits).numpy()
        return y.numpy().astype(int), scores
    scores = F.softmax(logits, dim=-1).numpy()
    return y.numpy(), scores


def _metrics(y_true, scores, multilabel: bool):
    from sklearn.metrics import roc_auc_score
    try:
        if multilabel:
            auc = float(roc_auc_score(y_true, scores, average="macro"))
            preds = (scores >= 0.5).astype(int)
            acc = float((preds == y_true).mean())
        else:
            n = scores.shape[1]
            if n == 2:
                auc = float(roc_auc_score(y_true, scores[:, 1]))
            else:
                auc = float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro"))
            preds = scores.argmax(1)
            acc = float((preds == y_true).mean())
    except Exception:
        auc, acc = float("nan"), float("nan")
    return {"auc": auc, "acc": acc}


def evaluate_one(subset: str, cfg: dict, model_kind: str) -> dict:
    """model_kind in {'baseline', 'distill', 'teacher_probe'}."""
    log = get_logger(f"eval.{subset}.{model_kind}")
    info = get_info(subset)
    multilabel = is_multilabel(subset)
    paths = per_subset_paths(cfg, subset)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"

    if model_kind in ("baseline", "distill"):
        ckpt = paths["checkpoint_dir"] / f"{model_kind}.pt"
        if not ckpt.exists():
            log.warning("no checkpoint; skipping")
            return {"auc": float("nan"), "acc": float("nan"), "train_time_min": float("nan")}
        model = build_student(info["n_classes"]).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        loader = get_loader(subset, "test", cfg, batch_size=cfg["batch_size"], shuffle=False)
        y_true, scores = _eval_logits(model, loader, device, multilabel)
    else:  # teacher_probe — evaluated from cached features through linear head
        ckpt = paths["checkpoint_dir"] / "teacher_probe.pt"
        feats_p = paths["cache_dir"] / "features_test.pt"
        labs_p = paths["cache_dir"] / "labels_test.pt"
        if not (ckpt.exists() and feats_p.exists() and labs_p.exists()):
            log.warning("teacher_probe artefacts missing; skipping")
            return {"auc": float("nan"), "acc": float("nan"), "train_time_min": float("nan")}
        head = LinearHead(cfg["teacher_feature_dim"], info["n_classes"]).to(device)
        head.load_state_dict(torch.load(ckpt, map_location=device))
        head.eval()
        feats = torch.load(feats_p).to(device)
        labs = torch.load(labs_p)
        with torch.no_grad():
            logits = head(feats).cpu()
        if multilabel:
            scores = torch.sigmoid(logits).numpy()
            y_true = labs.numpy().astype(int)
        else:
            import torch.nn.functional as F
            scores = F.softmax(logits, dim=-1).numpy()
            y_true = labs.squeeze(-1).numpy()

    m = _metrics(y_true, scores, multilabel)

    # Pull train_time from history if available
    history_path = paths["log_dir"] / f"{model_kind}_history.json"
    if history_path.exists():
        h = json.loads(history_path.read_text(encoding="utf-8"))
        m["train_time_min"] = h["best"].get("train_time_min", float("nan"))
    else:
        m["train_time_min"] = float("nan")

    log.info(f"test auc={m['auc']:.4f} acc={m['acc']:.4f}")
    return m


def evaluate_all(cfg: dict) -> Path:
    """Evaluate every (subset, model) cell and write results/metrics.csv."""
    out = cfg["paths"]["results"] / "metrics.csv"
    rows = []
    for subset in cfg["subsets"]:
        for model_kind in ("baseline", "teacher_probe", "distill"):
            m = evaluate_one(subset, cfg, model_kind)
            rows.append({
                "subset": subset, "model": model_kind,
                "auc": round(m["auc"], 4), "acc": round(m["acc"], 4),
                "train_time_min": m.get("train_time_min", float("nan")),
            })
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "model", "auc", "acc", "train_time_min"])
        w.writeheader()
        w.writerows(rows)
    return out
