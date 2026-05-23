"""Loss for the Perch-decoder: a classification term (focal/BCE, reused from
src/losses.py) + a pairwise ranking term (an AUC surrogate, since the project
metric is rank-based macro-AUC).

Ranking term (per sample): every positive class should outscore every negative class.
    L_rank = mean_{p in pos, n in neg} softplus(logit[n] - logit[p])
           = mean log(1 + exp(logit[n] - logit[p]))
softplus is ~0 when logit[p] >> logit[n] and grows when a negative outscores a positive.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import FocalBCELoss, BCEWithLogitsLossWrapper


def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits/targets: (B, C). Targets are binary multi-hot (OR labels keep them binary).
    Averages softplus(s_neg - s_pos) over all positive x negative pairs, per sample,
    then over samples that have at least one such pair."""
    S = logits
    pos = (targets > 0.5).float()          # (B, C)
    neg = (targets <= 0.5).float()         # strict negatives (label == 0)
    # M[b, p, n] = S[b, n] - S[b, p]
    M = S.unsqueeze(1) - S.unsqueeze(2)    # (B, C(=p), C(=n))
    mask = pos.unsqueeze(2) * neg.unsqueeze(1)        # (B, p, n)
    terms = F.softplus(M) * mask
    pair_counts = mask.sum(dim=(1, 2))                # (B,)
    per_sample = terms.sum(dim=(1, 2)) / pair_counts.clamp(min=1.0)
    valid = pair_counts > 0
    if valid.any():
        return per_sample[valid].mean()
    return logits.sum() * 0.0              # keeps graph; no valid pairs in batch


def auc_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, cap: float = 0.0) -> torch.Tensor:
    """CROSS-sample per-class AUC surrogate (the correct macro-AUC geometry — see
    research_reports/auc_ranking_hard_negatives_label_noise.md). For each class, the windows where
    it is PRESENT should outscore the windows where it is ABSENT, across the batch:
        mean_c  mean_{i in pos_c, j in neg_c}  softplus(s[j,c] - s[i,c])
    `cap` (>0) clamps any single pair's contribution → noise-safe (a lone mislabeled hard negative
    can't dominate). Pairs are formed across the batch dim per class, so a useful batch needs both
    present and absent windows for a class (true for the common classes at B=256)."""
    pos = (targets > 0.5).float()                  # (B, C)
    neg = 1.0 - pos
    s = logits.t()                                 # (C, B)
    diff = s.unsqueeze(1) - s.unsqueeze(2)         # (C, i, j): s[c,j] - s[c,i]
    mask = pos.t().unsqueeze(2) * neg.t().unsqueeze(1)        # i = present window, j = absent window
    term = F.softplus(diff)
    if cap and cap > 0:
        term = term.clamp(max=cap)
    pair_counts = mask.sum(dim=(1, 2))             # (C,) = n_pos_c * n_neg_c
    per_class = (term * mask).sum(dim=(1, 2)) / pair_counts.clamp(min=1.0)
    valid = pair_counts > 0
    return per_class[valid].mean() if valid.any() else logits.sum() * 0.0


class PerchDecoderLoss(nn.Module):
    """bce_weight*(focal|bce) + rank_weight*within-sample-rank + auc_rank_weight*cross-sample-AUC-rank.
    Both ranking terms are ALWAYS logged (detached) for monitoring; they enter the gradient only when
    their weight > 0. `rank_weight` (within-window) is the wrong geometry for macro-AUC and defaults 0;
    `auc_rank_weight` (cross-window per-class) is the correct surrogate."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.loss_fn == "focal":
            self.clf = FocalBCELoss(gamma=cfg.focal_gamma, alpha=cfg.focal_alpha,
                                    label_smoothing=cfg.label_smoothing)
        else:
            self.clf = BCEWithLogitsLossWrapper(label_smoothing=cfg.label_smoothing)
        self.bce_weight = cfg.bce_weight
        self.rank_weight = cfg.rank_weight
        self.auc_rank_weight = getattr(cfg, "auc_rank_weight", 0.0)
        self.auc_rank_cap = getattr(cfg, "auc_rank_cap", 0.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        clf = self.clf(logits, targets)
        total = self.bce_weight * clf
        comp = {"clf": float(clf.detach())}
        for name, fn, w in (
            ("rank", lambda: pairwise_ranking_loss(logits, targets), self.rank_weight),
            ("auc_rank", lambda: auc_ranking_loss(logits, targets, self.auc_rank_cap), self.auc_rank_weight),
        ):
            if w > 0:                              # gradient term
                v = fn(); total = total + w * v; comp[name] = float(v.detach())
            else:                                  # monitoring only (no graph)
                with torch.no_grad():
                    comp[name] = float(fn())
        return total, comp
