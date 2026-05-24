"""LEVM model.

  spatial (B, 64, 1536) ─► spatial_proj + pos + metadata
                       ─► TransformerEncoder ─► h (B, 64, d=384)
                                                 │
        ┌────────────────────────────────────────┴────────────────────────────────────┐
        ▼                                                                             ▼
  Protohead (z-head):                                                            Residual MLP (y2 path)
    proto (C=14795, K, d), proto_w (C, K), proto_b (C), scale                      mean_t h ─► MLP ─► (B, 234)
    cos-sim(h, proto) ─► max-over-tokens ─► Σ_k w·sim_k + b ─► z_logit (B, 14795)  gated per-class by α=σ(g)
                                                 │                                          │
                                            z_prob = σ(z_logit)                             │
                                                 │                                          │
                                                 ▼                                          │
                                    A (234, 14795, sparse identity-init)                    │
                                    map_logit = z_prob @ A^T + b                            │
                                                 │                                          │
                                                 └──── y1_logit = map_logit + α * residual ─┘

A is initialised sparse-identity (A[j, perch_col[j]] = init_A_val for 203 mapped j; 0 for 31 not-in-Perch).
α gate logits init to -3 (sigmoid ≈ 0.047) — residual quiet at init, so 203 mapped classes flow through A
and the 31 not-in-Perch classes only get a signal once L_y1 pushes their α up.

Protohead memory: B*T*C*K = 256*64*14795*4 ≈ 970M floats; we chunk along C (`proto_chunk`) so the
intermediate `sim` tensor is bounded to (B, T, chunk, K) fp16 ≈ 130 MB at chunk=1024.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentEventModel(nn.Module):
    """The full LEVM. `forward(spatial, perch_logits, hour, site, month)` returns the 234-d y1 logits
    (so the shared `evaluate_all` works unchanged). `forward_train(...)` returns a dict with all
    intermediates (z_logit, map_logit, residual_logit, α) needed by `LEVMLoss`."""

    def __init__(self, cfg, num_sites: int, perch_col):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        C = cfg.num_canonical            # 14795 — z-space (Perch's full taxonomy)
        Y = cfg.num_classes              # 234   — y1-space (student target)
        K = cfg.num_prototypes
        self.C, self.Y, self.K, self.d = C, Y, K, d

        # ---- Encoder (transformation/extraction layers BEFORE the protohead) ----
        self.spatial_proj = nn.Linear(cfg.spatial_dim, d)
        self.spatial_pos = nn.Parameter(torch.randn(cfg.n_spatial_tokens, d) * 0.02)
        self.use_meta = cfg.use_metadata
        if self.use_meta:
            self.hour_emb = nn.Embedding(25, d)                                 # 0..23 + unknown(24)
            self.site_emb = nn.Embedding(num_sites, d)
            self.month_emb = nn.Embedding(13, d)                                # 1..12 + unknown(0)
        enc = nn.TransformerEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
                                         batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, cfg.n_encoder_layers)

        # ---- Protohead (z-head) on C=14795 canonical Perch classes ----
        # Init: prototypes are small-random; proto_w starts uniform 1/K (avg over K prototypes); proto_b=0;
        # proto_scale=10 (CLIP-style temperature so cos-sim ∈ [-1,1] occupies a usable BCE range).
        self.prototypes = nn.Parameter(torch.randn(C, K, d) * (d ** -0.5))      # (C, K, d)
        self.proto_w = nn.Parameter(torch.full((C, K), 1.0 / K))                # (C, K)
        self.proto_b = nn.Parameter(torch.zeros(C))                             # (C,)
        self.proto_scale = nn.Parameter(torch.tensor(10.0))
        self.proto_chunk = cfg.proto_chunk

        # ---- Sparse mapping matrix A: z (C=14795) -> y1 (Y=234), initialised to identity-like via perch_col ----
        pc = torch.as_tensor(np.asarray(perch_col), dtype=torch.long)           # (Y,) Perch idx per student class
        self.register_buffer("perch_col", pc.clamp(min=0))                      # (Y,) safe gather idx
        self.register_buffer("perch_mask", (pc >= 0).float())                   # (Y,) 1 if mapped, 0 if not-in-Perch
        # A[j, c] : how much canonical class c contributes to y1 class j. Sparse-identity init.
        A_init = torch.zeros(Y, C)
        valid = pc >= 0
        valid_pc = pc[valid].clamp(min=0)
        A_init[torch.nonzero(valid, as_tuple=True)[0], valid_pc] = cfg.init_A_val
        self.A = nn.Parameter(A_init)                                           # (Y, C)
        self.A_bias = nn.Parameter(torch.zeros(Y))                              # per-y1-class bias

        # ---- Residual MLP (y2 path): pooled h -> Y; per-class gated by α=σ(g) ----
        self.residual = nn.Sequential(
            nn.Linear(d, cfg.residual_hidden),
            nn.GELU(),
            nn.Linear(cfg.residual_hidden, Y),
        )
        # Init residual gate low so the model starts by explaining y1 through z (canonical) only.
        self.residual_gate_logit = nn.Parameter(torch.full((Y,), float(cfg.residual_gate_init_logit)))

    # -- internals --------------------------------------------------------------------------------------

    def encode(self, spatial, hour, site, month):
        """64 Perch spatial tokens -> contextual representation h (B, 64, d)."""
        h = self.spatial_proj(spatial) + self.spatial_pos.unsqueeze(0)
        if self.use_meta:
            h = h + (self.hour_emb(hour) + self.site_emb(site) + self.month_emb(month)).unsqueeze(1)
        return self.encoder(h)

    def protohead(self, h):
        """Chunked protohead over C=14795 to bound memory. Returns z_logit: (B, C) and z_prob: (B, C).
        The chunked loop computes one slice of `sim` at a time so the intermediate tensor stays at
        (B, T, chunk, K) instead of (B, T, C, K) — necessary at our 14795-class scale."""
        B, T, d = h.shape
        h_n = F.normalize(h, dim=-1)                                            # (B, T, d) unit-norm
        proto_n = F.normalize(self.prototypes, dim=-1)                          # (C, K, d) unit-norm
        outs = []
        for c0 in range(0, self.C, self.proto_chunk):
            c1 = min(self.C, c0 + self.proto_chunk)
            P_chunk = proto_n[c0:c1]                                            # (chunk, K, d)
            sim = torch.einsum('btd,ckd->btck', h_n, P_chunk)                   # (B, T, chunk, K) ∈ [-1,1]
            max_sim = sim.max(dim=1).values * self.proto_scale                  # (B, chunk, K), token-pool
            y = (max_sim * self.proto_w[c0:c1].unsqueeze(0)).sum(-1) + self.proto_b[c0:c1]
            outs.append(y)                                                      # (B, chunk)
        z_logit = torch.cat(outs, dim=1)                                        # (B, C)
        return z_logit

    def orthogonality_loss(self):
        """Within-class K-prototype orthogonality penalty (Perch-style). Averaged over C=14795 (expensive
        when ortho_weight>0; cfg keeps it off by default since C is large and the regulariser is dominated
        by sheer size of the prototype bank)."""
        P_n = F.normalize(self.prototypes, dim=-1)                              # (C, K, d)
        gram = torch.einsum('ckd,cmd->ckm', P_n, P_n)                            # (C, K, K)
        I = torch.eye(P_n.size(1), device=P_n.device).unsqueeze(0)
        return (gram - I).pow(2).mean()

    # -- forward ----------------------------------------------------------------------------------------

    def _y1_from_z(self, z_prob, h_pool):
        """z_prob (B, C) + h_pool (B, d) -> y1_logit (B, Y), residual_logit (B, Y), α (Y,)."""
        map_logit = z_prob @ self.A.t() + self.A_bias                            # (B, Y)
        residual_logit = self.residual(h_pool)                                   # (B, Y)
        alpha = torch.sigmoid(self.residual_gate_logit)                          # (Y,) ∈ (0, 1)
        y1_logit = map_logit + alpha.unsqueeze(0) * residual_logit
        return y1_logit, map_logit, residual_logit, alpha

    def forward(self, spatial, perch_logits, hour, site, month):
        """Inference signature — matches DLVM so `evaluate_all` works unchanged.
        `perch_logits` is unused here (LEVM doesn't have an additive Perch prior — the Perch info is the
        DISTILLATION TARGET, not an input). We accept it for signature compatibility."""
        h = self.encode(spatial, hour, site, month)                              # (B, T, d)
        z_logit = self.protohead(h)                                              # (B, C)
        z_prob = torch.sigmoid(z_logit)
        h_pool = h.mean(dim=1)                                                   # (B, d)
        y1_logit, _, _, _ = self._y1_from_z(z_prob, h_pool)
        return y1_logit

    def forward_train(self, spatial, perch_logits, hour, site, month):
        """Training path — returns intermediates so LEVMLoss can compute the z + y1 + reg losses."""
        h = self.encode(spatial, hour, site, month)                              # (B, T, d)
        z_logit = self.protohead(h)                                              # (B, C)
        z_prob = torch.sigmoid(z_logit)
        h_pool = h.mean(dim=1)                                                   # (B, d)
        y1_logit, map_logit, residual_logit, alpha = self._y1_from_z(z_prob, h_pool)
        return {
            "y1_logit": y1_logit,                                                # (B, Y)
            "z_logit": z_logit,                                                  # (B, C)
            "z_prob": z_prob,                                                    # (B, C)
            "map_logit": map_logit,                                              # (B, Y) — for diagnostics
            "residual_logit": residual_logit,                                    # (B, Y) — for diagnostics
            "alpha": alpha,                                                      # (Y,)   — for diagnostics + L1 reg
        }
