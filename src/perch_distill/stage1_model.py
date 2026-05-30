"""Stage 1 — adapted Perch protohead.

Architecture (per plan):
  spatial features (B, S=64, 1536)
       │
       │ (frozen) perch_protos: (14795, 1536, 4)
       │ (frozen) perch_kernel: (14795, 4)
       │ (frozen) perch_bias:   (14795,)
       │
       │ adapted_protos = einsum("ce, exd -> cxd", W, perch_protos)   # (234, 1536, 4)
       │ where W is (234, 14795), learnable.
       │
       │ Per-class combine + bias are learnable as well (init from class_map):
       │    adapted_kernel: (234, 4) — learnable
       │    adapted_bias:   (234,)   — learnable
       │
       ▼
  cos-sim spatial × adapted_protos  →  (B, S, 234, 4)
       │
       ▼ (max over spatial)
  pooled (B, 234, 4)
       │
       ▼ sum over K with adapted_kernel + bias
  logits (B, 234)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptedProtohead(nn.Module):
    def __init__(self, perch_protohead_npz: str, class_map_csv: str, n_classes: int = 234):
        super().__init__()
        # Load Perch protohead (frozen buffers — never updated by optimiser)
        data = np.load(perch_protohead_npz)
        perch_protos = torch.from_numpy(data["prototypes"]).float()          # (14795, 1536, 4)
        perch_kernel = torch.from_numpy(data["protop_kernel"]).float()       # (14795, 4)
        perch_bias   = torch.from_numpy(data["bias"]).float()                # (14795,)
        n_perch = perch_protos.shape[0]
        emb_dim = perch_protos.shape[1]; K = perch_protos.shape[2]
        self.n_perch = n_perch; self.n_classes = n_classes; self.K = K; self.emb_dim = emb_dim

        self.register_buffer("perch_protos", perch_protos)                   # frozen
        # Class map → init W from the mapping
        import pandas as pd
        cmap = pd.read_csv(class_map_csv).sort_values("our_id").reset_index(drop=True)
        assert len(cmap) == n_classes, f"class_map has {len(cmap)} rows, expected {n_classes}"
        pc_ids = cmap["perch_class_id"].values.astype(np.int64)               # (234,) ; -1 for unmapped
        W = torch.full((n_classes, n_perch), 1.0 / n_perch, dtype=torch.float32)  # uniform fallback
        kernel_init = torch.zeros(n_classes, K)
        bias_init = torch.zeros(n_classes)
        n_mapped = 0
        for c in range(n_classes):
            pid = int(pc_ids[c])
            if 0 <= pid < n_perch:
                W[c] = 0.0
                W[c, pid] = 1.0                                                # copy Perch's prototype for this class
                kernel_init[c] = perch_kernel[pid]                            # inherit kernel
                bias_init[c]   = perch_bias[pid]                              # inherit bias
                n_mapped += 1
        self.W = nn.Parameter(W)                                              # (234, 14795) — learnable
        self.adapted_kernel = nn.Parameter(kernel_init)                       # (234, 4)
        self.adapted_bias   = nn.Parameter(bias_init)                         # (234,)
        # Save mapped-mask so the trainer can optionally freeze those W rows (keeps Perch init intact)
        mapped_mask = torch.zeros(n_classes, dtype=torch.bool)
        for c in range(n_classes):
            pid = int(pc_ids[c])
            if 0 <= pid < n_perch: mapped_mask[c] = True
        self.register_buffer("mapped_mask", mapped_mask)
        print(f"[AdaptedProtohead] {n_mapped}/{n_classes} classes initialised from class_map "
              f"(the rest start as uniform mix; W has {W.numel()/1e6:.2f}M params)")

    def freeze_mapped_W_rows(self):
        """After init, freeze the W rows for the 203 mapped classes via gradient mask hook.
        Only the 31 unmapped W rows + adapted_kernel + adapted_bias remain learnable.
        Keeps Perch's well-calibrated mapped prototypes intact during training."""
        mask = self.mapped_mask.float().unsqueeze(1)                           # (234, 1)
        def hook(grad):
            return grad * (1.0 - mask.to(grad.device))                         # zero-out mapped rows
        self.W.register_hook(hook)
        print(f"[AdaptedProtohead] froze {int(self.mapped_mask.sum())} mapped W rows; "
              f"only {int((~self.mapped_mask).sum())} unmapped rows + kernel/bias learn")

    def adapted_prototypes(self) -> torch.Tensor:
        """Compute (234, 1536, 4) adapted prototypes from the linear-mix.  This is the actual
        prototype tensor used at inference; cache it for fast inference once W stops moving."""
        return torch.einsum("ce, exd -> cxd", self.W, self.perch_protos)

    def cos_sim(self, spatial: torch.Tensor) -> torch.Tensor:
        """spatial (B, S, 1536) → (B, S, n_classes, K) cos-similarity. eps avoids NaN on dead tokens."""
        protos = self.adapted_prototypes()                                    # (234, 1536, 4)
        sp_n = F.normalize(spatial, dim=-1, eps=1e-6)                         # (B, S, 1536)
        pr_n = F.normalize(protos, dim=1, eps=1e-6)                           # (234, 1536, 4)
        return torch.einsum("bsd, cdk -> bsck", sp_n, pr_n)

    def head_from_sim(self, sim: torch.Tensor) -> torch.Tensor:
        """sim (B, S, n_classes, K) → logits (B, n_classes).  Max-pool spatial, kernel-combine K."""
        pooled, _ = sim.max(dim=1)                                            # (B, 234, 4)
        return (pooled * self.adapted_kernel.unsqueeze(0)).sum(dim=-1) + self.adapted_bias

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        return self.head_from_sim(self.cos_sim(spatial))
