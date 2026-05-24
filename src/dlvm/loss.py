"""DLVM losses. The Phase-1 headline is ASL (Asymmetric Loss, Ben-Baruch et al. 2021): for multi-label
targets it focuses positives and negatives differently and CLIPS confident negatives, so a window that
clearly contains an *unlabelled* background class (predicted high, labelled 0 — our focal cicada problem)
contributes ~0 loss instead of being suppressed. Phase 2+ adds the ELBO terms (recon + KL); the selector
returns total + a comp dict so the trainer logs each term.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import FocalBCELoss, BCEWithLogitsLossWrapper


class AsymmetricLoss(nn.Module):
    """ASL for multi-label classification. gamma_neg > gamma_pos focuses on positives; `clip` shifts the
    negative probability so very-confident negatives (likely mislabelled positives) get zero gradient."""

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        xs_pos = p
        xs_neg = 1.0 - p
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)                 # probability shift for negatives
        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg
        # asymmetric focusing (modulator computed without grad, per the reference impl)
        with torch.no_grad():
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            w = (1.0 - pt) ** gamma
        return -(loss * w).sum(dim=1).mean()                            # sum over classes, mean over batch


class MNARLikelihoodLoss(nn.Module):
    """L3 (principled). Models the *generative* annotation process explicitly:
        z_c ~ Bernoulli(p_c(x))           true presence of class c (we predict p_c from features)
        b_c ~ Bernoulli(π_c)              annotation propensity — *learned per class*
        y_c = z_c AND b_c                 observed label is "present AND annotated"

    Then:  P(y_c=1 | x) = p_c · π_c       P(y_c=0 | x) = 1 − p_c · π_c
    Loss = standard NLL of the joint event. **Inference uses p_c only** (π is annotation-side, not test-time).
    Init π ~ 0.95 so the loss starts ≈ BCE; π drifts down only if the data supports a missing-label rate.
    Replaces the hard-mask MNAR that failed earlier — this is the smooth-likelihood version."""

    def __init__(self, num_classes, init_pi: float = 0.95):
        super().__init__()
        init_logit = float(np.log(init_pi / (1 - init_pi)))
        self.propensity_logit = nn.Parameter(torch.full((num_classes,), init_logit))

    def forward(self, logits, targets):
        eps = 1e-7
        p = torch.sigmoid(logits).clamp(eps, 1 - eps)                              # (B, C) presence prob
        pi = torch.sigmoid(self.propensity_logit).clamp(eps, 1 - eps).unsqueeze(0)  # (1, C) propensity
        joint = (p * pi).clamp(eps, 1 - eps)                                       # P(y=1|x)
        nll = -(targets * torch.log(joint) + (1 - targets) * torch.log(1 - joint))
        return nll.mean()


class SoftmaxCENormLoss(nn.Module):
    """Perch 2.0's classifier loss (Hamer et al. 2025, §2.3 — *"...softmax activation layer and a cross
    entropy loss using a target vector where each of the k target classes (species) has the value 1/k. …
    We have found this to train faster than … sigmoid binary-cross-entropy"*).

    Semantics: the multi-hot UNION label `y ∈ {0,1}^C` is **normalized to a probability distribution**
    `y_norm = y / k` where `k = #present classes` in the window — so the present classes share unit
    probability mass. Loss is standard softmax cross-entropy over the C classes. All-zero rows contribute
    zero loss by construction. Train-time only; at inference rank by logits/sigmoid as usual.
    """

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        # Normalize multi-hot to sum-1 per row (1/k for each of k present classes).
        denom = targets.sum(dim=-1, keepdim=True).clamp(min=1e-9)                 # (B, 1)
        y_norm = targets / denom                                                  # (B, C); all-zero rows stay 0
        log_p = F.log_softmax(logits, dim=-1)                                     # (B, C)
        return -(y_norm * log_p).sum(dim=-1).mean()                              # CE, mean over batch


class DLVMLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.loss_fn == "softmax_ce_norm":
            self.clf = SoftmaxCENormLoss()
        elif cfg.loss_fn == "mnar_lik":
            self.clf = MNARLikelihoodLoss(cfg.num_classes, init_pi=getattr(cfg, "mnar_init_pi", 0.95))
        elif cfg.loss_fn == "asl":
            self.clf = AsymmetricLoss(cfg.asl_gamma_neg, cfg.asl_gamma_pos, cfg.asl_clip)
        elif cfg.loss_fn == "focal":
            self.clf = FocalBCELoss(gamma=cfg.focal_gamma, alpha=cfg.focal_alpha, label_smoothing=cfg.label_smoothing)
        else:
            self.clf = BCEWithLogitsLossWrapper(label_smoothing=cfg.label_smoothing)
        # Phase 3b — MNAR partial-label mechanism: a labelled-negative that the model confidently predicts
        # PRESENT is likely a *missing* label (missing-not-at-random: faint/background positives go unlabelled),
        # so treat it as UNKNOWN (mask its loss) instead of a hard negative -> stops background-suppression.
        # Gated by a warmup (trainer flips `mnar_active`) so predictions are meaningful before we trust them.
        self.use_mnar = getattr(cfg, "use_mechanism", False)
        self.mnar_tau = getattr(cfg, "mnar_tau", 0.5)
        self.mnar_active = False
        self.last_mnar_masked = 0.0

    def _clf_loss(self, logits, targets):
        if not (self.use_mnar and self.mnar_active):
            return self.clf(logits, targets)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        with torch.no_grad():
            drop = (targets < 0.5) & (torch.sigmoid(logits) > self.mnar_tau)   # confident-predicted negatives
            self.last_mnar_masked = float(drop.float().mean().detach())
        return (bce * (~drop)).mean()                                          # masked terms -> 0, same B*C denom

    def forward(self, logits, targets, vae=None):
        clf = self._clf_loss(logits, targets)
        total = clf
        comp = {"clf": float(clf.detach())}
        # Phase 2+: vae = (recon_loss, kl_loss) already weighted; add and log.
        if vae is not None:
            recon, kl = vae
            total = total + recon + kl
            comp["recon"] = float(recon.detach()); comp["kl"] = float(kl.detach())
        return total, comp
