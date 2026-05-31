"""Stage 3 — unfreeze the adapted head and joint-train with EffNet.

Continues the Stage 2 objective (distill + supervised) but with both the backbone AND the adapted
head learnable.  Use lower lr for the head (it's already well-tuned) and the same lr for the
backbone (it has more room to grow into the new head).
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


def macro_auc(probs, targets):
    aucs = []
    for c in range(targets.shape[1]):
        if (targets[:, c] > 0).any() and (targets[:, c] < 1).any():
            aucs.append(roc_auc_score(targets[:, c], probs[:, c]))
    return float(np.mean(aucs)) if aucs else 0.0


def run_stage3(cfg: dict):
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
    # Load Stage 2 weights (backbone + projection); adapted_head buffers will be overwritten below
    s2_sd = torch.load(cfg["stage2_ckpt"], map_location=device)
    miss, unexp = model.load_state_dict(s2_sd, strict=False)
    print(f"[s3] loaded Stage 2 -> backbone+projection.  miss={len(miss)}  unexp={len(unexp)}")
    # Unfreeze adapted head
    model.unfreeze_adapted_head()

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    proj_params     = list(model.projection.parameters())
    head_params     = [p for p in model.adapted_head.parameters() if p.requires_grad]
    print(f"[s3] trainable: backbone {sum(p.numel() for p in backbone_params)/1e6:.2f}M  "
          f"proj {sum(p.numel() for p in proj_params)/1e6:.2f}M  "
          f"head {sum(p.numel() for p in head_params)/1e6:.2f}M")

    n_epochs = cfg["epochs"]; lr_bb = cfg["lr_backbone"]; lr_head = cfg["lr_head"]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_bb},
        {"params": proj_params,     "lr": lr_bb},
        {"params": head_params,     "lr": lr_head},
    ], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer,
        max_lr=[lr_bb, lr_bb, lr_head], total_steps=n_epochs * len(train_dl),
        pct_start=0.05, anneal_strategy="cos")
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
                L_distill = F.binary_cross_entropy_with_logits(student_pl, torch.sigmoid(pl_target))
                L_sup     = F.binary_cross_entropy_with_logits(student_ad, y)
                L = alpha * L_distill + (1.0 - alpha) * L_sup
            scaler.scale(L).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone_params + proj_params + head_params, 1.0)
            scaler.step(optimizer); scaler.update(); sched.step()
            losses.append(float(L.detach())); dl_s.append(float(L_distill.detach())); sl_s.append(float(L_sup.detach()))
        # Eval
        model.eval(); probs_a, targs = [], []
        with torch.no_grad():
            for b in val_dl:
                wav = b["wav"].to(device, non_blocking=True)
                with autocast("cuda", enabled=True):
                    _, al, _ = model(wav)
                probs_a.append(torch.sigmoid(al.float()).cpu().numpy())
                targs.append(b["label"].numpy())
        probs_a = np.concatenate(probs_a); targs = np.concatenate(targs)
        ss_auc = macro_auc(probs_a, targs)
        stats = {"epoch": ep, "train_loss": float(np.mean(losses)),
                 "distill_loss": float(np.mean(dl_s)), "sup_loss": float(np.mean(sl_s)),
                 "ss_auc_adapted": ss_auc, "time": time.time() - t0}
        history.append(stats)
        print(f"  ep {ep:02d}  L {stats['train_loss']:.4f}  distill {stats['distill_loss']:.4f}  "
              f"sup {stats['sup_loss']:.4f}  ss_auc {ss_auc:.4f}  ({stats['time']:.0f}s)")
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ss_auc > best:
            best = ss_auc
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({"epoch": ep, "ss_auc": ss_auc}, indent=2))
    print(f"[s3] DONE. best ss_auc={best:.4f} -> {exp_dir}/best_model.pt")
    return best
