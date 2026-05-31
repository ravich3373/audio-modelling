"""Stage 2 trainer — distill Perch protohead outputs into EfficientNet-B0; supervised on labels.

Both protoheads are frozen.  Only the EffNet backbone + 1280->1536 projection update.

Loss:
    L_distill = BCE_with_logits(student_perch_logits, sigmoid(cached_perch_logits))
    L_sup     = BCE_with_logits(student_adapted_logits, multi_hot_labels)
    L_total   = alpha * L_distill + (1 - alpha) * L_sup    (default alpha = 0.5)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .stage2_dataset import WavPerchLabelDataset
from .stage2_model import PerchDistillEfficientNet


def macro_auc(probs: np.ndarray, targets: np.ndarray) -> float:
    aucs = []
    for c in range(targets.shape[1]):
        if (targets[:, c] > 0).any() and (targets[:, c] < 1).any():
            aucs.append(roc_auc_score(targets[:, c], probs[:, c]))
    return float(np.mean(aucs)) if aucs else 0.0


def _evaluate(model, val_dl, device):
    model.eval(); probs_a, probs_p, targs = [], [], []
    with torch.no_grad():
        for b in val_dl:
            wav = b["wav"].to(device, non_blocking=True)
            # Eval in fp32 — avoids autocast NaN at the cost of a small speed loss on 566 windows.
            pl, al, _ = model(wav)
            probs_a.append(torch.sigmoid(al.float()).cpu().numpy())
            probs_p.append(torch.sigmoid(pl.float()).cpu().numpy())
            targs.append(b["label"].numpy())
    probs_a = np.concatenate(probs_a); probs_p = np.concatenate(probs_p); targs = np.concatenate(targs)
    probs_a = np.nan_to_num(probs_a, nan=0.5, posinf=1.0, neginf=0.0)
    probs_p = np.nan_to_num(probs_p, nan=0.5, posinf=1.0, neginf=0.0)
    return macro_auc(probs_a, targs), probs_a.shape, probs_p.shape


def run_stage2(cfg: dict):
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}")
    exp_dir = Path(cfg["exp_dir"]); exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_ds = WavPerchLabelDataset(cfg["feat_dir"], "train")
    val_ds   = WavPerchLabelDataset(cfg["feat_dir"], "val")
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                          persistent_workers=cfg["num_workers"] > 0)
    val_dl   = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                          num_workers=cfg["num_workers"])

    model = PerchDistillEfficientNet(
        perch_protohead_npz=cfg["perch_protohead_npz"],
        stage1_ckpt=cfg["stage1_ckpt"],
        backbone_name=cfg.get("backbone", "tf_efficientnet_b0.in1k"),
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable) / 1e6
    print(f"[s2] trainable params {n_trainable:.2f}M  (backbone + projection only)")

    n_epochs = cfg["epochs"]; lr = cfg["lr"]; wd = cfg.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr,
                                                  total_steps=n_epochs * len(train_dl),
                                                  pct_start=0.03, anneal_strategy="cos")
    scaler = GradScaler("cuda", enabled=True)

    alpha = cfg.get("distill_weight", 0.5)
    history, best = [], -1.0
    for ep in range(n_epochs):
        t0 = time.time(); model.train()
        losses, dl_s, sl_s = [], [], []
        for b in train_dl:
            wav = b["wav"].to(device, non_blocking=True)
            pl_target = b["perch_logits"].to(device, non_blocking=True)
            y         = b["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                student_pl, student_ad, _ = model(wav)
                target_pl_prob = torch.sigmoid(pl_target)                          # soft target
                L_distill = F.binary_cross_entropy_with_logits(student_pl, target_pl_prob)
                L_sup     = F.binary_cross_entropy_with_logits(student_ad, y)
                L = alpha * L_distill + (1.0 - alpha) * L_sup
            scaler.scale(L).backward()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer); scaler.update(); sched.step()
            losses.append(float(L.detach())); dl_s.append(float(L_distill.detach())); sl_s.append(float(L_sup.detach()))
        ss_auc, _, _ = _evaluate(model, val_dl, device)
        stats = {"epoch": ep, "train_loss": float(np.mean(losses)),
                 "distill_loss": float(np.mean(dl_s)), "sup_loss": float(np.mean(sl_s)),
                 "ss_auc_adapted": ss_auc, "lr": optimizer.param_groups[0]["lr"],
                 "time": time.time() - t0}
        history.append(stats)
        print(f"  ep {ep:02d}  L {stats['train_loss']:.4f}  distill {stats['distill_loss']:.4f}  "
              f"sup {stats['sup_loss']:.4f}  ss_auc {ss_auc:.4f}  ({stats['time']:.0f}s)")
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ss_auc > best:
            best = ss_auc
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({"epoch": ep, "ss_auc": ss_auc}, indent=2))
    print(f"[s2] DONE. best ss_auc={best:.4f} -> {exp_dir}/best_model.pt")
    return best
