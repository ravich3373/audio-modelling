"""Stage 3 — unfreeze the adapted head and joint-train with EffNet, BOTH heads in the loss.

Per the original plan:
  - Forward EffNet -> spatial features -> BOTH heads:
      Perch head    (FROZEN, 14795 cls):  student_perch_logits
      Adapted head  (UNFROZEN, 234 cls):  adapted_logits
  - Losses:
      L_distill = BCE(student_perch_logits, sigmoid(cached_perch_logits))   on ALL windows
      L_sup     = BCE(adapted_logits,       multi_hot_labels)               on ANNOTATED only
      L         = lambda_distill * L_distill + lambda_sup * L_sup
  - Backbone + projection + adapted_head all receive gradients.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .stage2_spatial import (PerchSpatialDistill, SpatialDistillDataset,
                              build_val_datasets, macro_auc, FrozenAdaptedHead)


class _FrozenPerchHead(nn.Module):
    """Loads raw Perch protohead weights from .npz; same cos-sim forward as FrozenAdaptedHead
    but on the FULL 14795-class prototype set."""
    def __init__(self, perch_protohead_npz: str):
        super().__init__()
        d = np.load(perch_protohead_npz)
        self.register_buffer("protos", torch.from_numpy(d["prototypes"]).float())     # (14795, 1536, 4)
        self.register_buffer("kernel", torch.from_numpy(d["protop_kernel"]).float())  # (14795, 4)
        self.register_buffer("bias",   torch.from_numpy(d["bias"]).float())           # (14795,)

    def forward(self, spatial):
        sp_n = F.normalize(spatial, dim=-1, eps=1e-6)
        pr_n = F.normalize(self.protos, dim=1, eps=1e-6)
        sim = torch.einsum("bsd, cdk -> bsck", sp_n, pr_n)
        pooled, _ = sim.max(dim=1)
        return (pooled * self.kernel.unsqueeze(0)).sum(dim=-1) + self.bias


def _load_stage1_into_head(model: PerchSpatialDistill, stage1_ckpt: str, perch_npz: str):
    s1 = torch.load(stage1_ckpt, map_location="cpu")
    W  = s1["W"].float(); ak = s1["adapted_kernel"].float(); ab = s1["adapted_bias"].float()
    P  = torch.from_numpy(np.load(perch_npz)["prototypes"]).float()
    adapted_protos = torch.einsum("ce, exd -> cxd", W, P)
    device = next(model.parameters()).device
    model.adapted_head.protos.data = adapted_protos.to(device)
    model.adapted_head.kernel.data = ak.to(device)
    model.adapted_head.bias.data   = ab.to(device)
    print(f"[s3] overrode adapted head with Stage 1 C weights")


def _unfreeze_adapted_head(model: PerchSpatialDistill):
    head = model.adapted_head
    p_init = head.protos.detach().clone()
    k_init = head.kernel.detach().clone()
    b_init = head.bias.detach().clone()
    for nm in ("protos", "kernel", "bias"):
        if nm in head._buffers: del head._buffers[nm]
    head.register_parameter("protos", nn.Parameter(p_init))
    head.register_parameter("kernel", nn.Parameter(k_init))
    head.register_parameter("bias",   nn.Parameter(b_init))
    print(f"[s3] adapted head unfrozen")


class TwoHeadModel(nn.Module):
    """Wraps PerchSpatialDistill and adds a FROZEN Perch head for the distillation BCE."""
    def __init__(self, base: PerchSpatialDistill, perch_protohead_npz: str):
        super().__init__()
        self.base = base
        self.perch_head = _FrozenPerchHead(perch_protohead_npz)
        for p in self.perch_head.parameters(): p.requires_grad = False                 # explicitly freeze

    def forward(self, wav):
        spatial = self.base.backbone.encode_spatial(wav)                              # (B, 64, 1536)
        perch_logits   = self.perch_head(spatial)                                     # (B, 14795)
        adapted_logits = self.base.adapted_head(spatial)                              # (B, 234)
        return perch_logits, adapted_logits


def run_stage3(cfg: dict):
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}")
    exp_dir = Path(cfg["exp_dir"]); exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    val_fold = cfg.get("val_fold", 0)
    train_ds = SpatialDistillDataset(cfg["feat_dir"], include_unlabelled=True,
                                       val_fold=val_fold, include_perch_logits=True)
    ss_val_ds, focal_val_ds = build_val_datasets(cfg["feat_dir"], val_fold=val_fold)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                          persistent_workers=cfg["num_workers"] > 0)
    ss_dl    = DataLoader(ss_val_ds,    batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    focal_dl = DataLoader(focal_val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    base = PerchSpatialDistill(cfg["perch_protohead_npz"], cfg["stage1_init_pt"]).to(device)
    s2_sd = torch.load(cfg["stage2_ckpt"], map_location=device)
    miss, unexp = base.load_state_dict(s2_sd, strict=False)
    print(f"[s3] loaded Stage 2: miss={len(miss)} unexp={len(unexp)}")
    _load_stage1_into_head(base, cfg["stage1_C_ckpt"], cfg["perch_protohead_npz"])
    _unfreeze_adapted_head(base)

    model = TwoHeadModel(base, cfg["perch_protohead_npz"]).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[s3] trainable {sum(p.numel() for p in trainable)/1e6:.2f}M "
          f"(backbone + projection + adapted head; Perch head FROZEN)")

    lr_bb = cfg["lr_backbone"]; lr_head = cfg["lr_head"]
    optimizer = torch.optim.AdamW([
        {"params": base.backbone.parameters(),     "lr": lr_bb},
        {"params": base.adapted_head.parameters(), "lr": lr_head},
    ], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer,
        max_lr=[lr_bb, lr_head], total_steps=cfg["epochs"] * len(train_dl),
        pct_start=0.05, anneal_strategy="cos")
    scaler = GradScaler("cuda", enabled=True)
    lam_distill = cfg.get("lambda_distill", 1.0)
    lam_sup     = cfg.get("lambda_sup", 1.0)

    def _predict(dl):
        model.eval(); probs, targs = [], []
        with torch.no_grad():
            for b in dl:
                wav = b["wav"].to(device, non_blocking=True)
                _, al = model(wav)
                probs.append(torch.sigmoid(al.float()).cpu().numpy())
                targs.append(b["label"].numpy())
        probs = np.concatenate(probs); targs = np.concatenate(targs)
        return np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0), targs

    ss_p0, ss_t0 = _predict(ss_dl); fo_p0, fo_t0 = _predict(focal_dl)
    full_p0 = np.concatenate([ss_p0, fo_p0]); full_t0 = np.concatenate([ss_t0, fo_t0])
    print(f"[s3] PRE-TRAIN  ss {macro_auc(ss_p0, ss_t0):.4f}  "
          f"focal {macro_auc(fo_p0, fo_t0):.4f}  full {macro_auc(full_p0, full_t0):.4f}")

    history, best = [], -1.0
    for ep in range(cfg["epochs"]):
        t0 = time.time(); model.train()
        d_losses, s_losses = [], []
        for b in train_dl:
            wav     = b["wav"].to(device, non_blocking=True)
            pl_tgt  = b["perch_logits_target"].to(device, non_blocking=True)
            y       = b["label"].to(device, non_blocking=True)
            is_lab  = b["is_labelled"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                student_perch_logits, adapted_logits = model(wav)
                # BCE on Perch logits — soft target = sigmoid(cached Perch logits)
                L_distill = F.binary_cross_entropy_with_logits(student_perch_logits, torch.sigmoid(pl_tgt))
                if is_lab.any():
                    L_sup = F.binary_cross_entropy_with_logits(adapted_logits[is_lab], y[is_lab])
                else:
                    L_sup = torch.tensor(0.0, device=device)
                L = lam_distill * L_distill + lam_sup * L_sup
            scaler.scale(L).backward()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer); scaler.update(); sched.step()
            d_losses.append(float(L_distill.detach())); s_losses.append(float(L_sup.detach()))
        ss_p, ss_t = _predict(ss_dl); fo_p, fo_t = _predict(focal_dl)
        full_p = np.concatenate([ss_p, fo_p]); full_t = np.concatenate([ss_t, fo_t])
        ss_auc = macro_auc(ss_p, ss_t); fo_auc = macro_auc(fo_p, fo_t); full_auc = macro_auc(full_p, full_t)
        stats = {"epoch": ep, "distill_loss": float(np.mean(d_losses)),
                 "sup_loss": float(np.mean(s_losses)),
                 "ss_auc": ss_auc, "focal_auc": fo_auc, "full_auc": full_auc,
                 "time": time.time() - t0}
        history.append(stats)
        print(f"  ep {ep:02d}  perchBCE {stats['distill_loss']:.4f}  supBCE {stats['sup_loss']:.4f}  "
              f"ss {ss_auc:.4f}  focal {fo_auc:.4f}  full {full_auc:.4f}  ({stats['time']:.0f}s)",
              flush=True)
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(base.state_dict(), exp_dir / "last_model.pt")
        if full_auc > best:
            best = full_auc
            torch.save(base.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({
                "epoch": ep, "ss_auc": ss_auc, "focal_auc": fo_auc, "full_auc": full_auc}, indent=2))
    print(f"[s3] DONE. best full_auc={best:.4f} -> {exp_dir}/best_model.pt")
    return best
