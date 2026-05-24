"""DLVM network on frozen Perch features. Phase 1 (this file) is the discriminative core:

  64 spatial tokens -> spatial_proj + pos + metadata -> Transformer ENCODER
  -> 234 learnable class-query embeddings cross-attend (Query2Label) -> per-class logit
  -> + additive Perch-protohead-max prior (gather covered protohead logits, learnable per-class scale)

The class-query embeddings are deliberately the shared "sound-class anchors": Phase 2+ will reuse them as
the GMM-prior component means and the generative decoder's conditioning tokens. Phase 1 keeps the VAE off,
so `forward` is purely discriminative and returns 234 logits (eval/diagnostics compatible).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DLVM(nn.Module):
    def __init__(self, cfg, num_sites: int, perch_col):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.spatial_proj = nn.Linear(cfg.spatial_dim, d)
        self.spatial_pos = nn.Parameter(torch.randn(cfg.n_spatial_tokens, d) * 0.02)
        self.use_meta = cfg.use_metadata
        if self.use_meta:
            self.hour_emb = nn.Embedding(25, d)
            self.site_emb = nn.Embedding(num_sites, d)
            self.month_emb = nn.Embedding(13, d)
        # Perch INPUT conditioning: prepend perch_proj(perch_logits) as a "context token" to the encoder,
        # so the latent reasons over (spatial features + Perch's classification + metadata) jointly.
        self.use_perch_input = getattr(cfg, "use_perch_input", False)
        if self.use_perch_input:
            self.perch_proj = nn.Linear(cfg.perch_logits_dim, d)                   # 14795 -> d
        enc = nn.TransformerEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
                                         batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, cfg.n_encoder_layers)

        # shared sound-class anchors: classifier queries now; GMM means / decoder conditioning later
        self.class_queries = nn.Parameter(torch.randn(cfg.num_classes, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
                                         batch_first=True, activation="gelu", norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, cfg.n_decoder_layers)
        self.cls_w = nn.Parameter(torch.randn(cfg.num_classes, d) * (d ** -0.5))   # per-class readout
        self.cls_b = nn.Parameter(torch.zeros(cfg.num_classes))

        # Perch-protohead-max prior: gather the covered protohead logit per class, learnable per-class scale
        self.use_perch_prior = cfg.use_perch_prior
        pc = torch.as_tensor(np.asarray(perch_col), dtype=torch.long)
        self.register_buffer("perch_col", pc.clamp(min=0))
        self.register_buffer("perch_mask", (pc >= 0).float())
        if self.use_perch_prior:
            self.prior_scale = nn.Parameter(torch.zeros(cfg.num_classes))          # start at 0 -> identity init

        # ---- Phase 2+ : per-token VAE on the encoder features (latent shaping / domain alignment) ----
        self.use_vae = cfg.use_vae
        self.use_gmm_prior = getattr(cfg, "use_gmm_prior", False) and self.use_vae
        if self.use_vae:
            L = cfg.latent_dim
            self.to_latent = nn.Linear(d, 2 * L)                                   # q(z_t|·): (mu, logvar)
            self.from_latent = nn.Linear(L, d)
            self.recon_head = nn.Linear(d, cfg.spatial_dim)                        # p(x_t|z_t): reconstruct the Perch token
            # ---- Phase 3a: GMM(K+1) prior tied to the class anchors (+ a background component) ----
            if self.use_gmm_prior:
                self.class_prior_mean = nn.Linear(d, L)                            # class-query anchor -> its latent component mean
                self.bg_prior_mean = nn.Parameter(torch.zeros(L))                  # (K+1)-th "non-target / background" component
            # ---- Phase 4: iVAE — metadata-conditioned prior p(z|u)=N(mu(u),diag) so the latent factors out
            #               site/hour/month-driven variation (identifiability; aimed at the focal->soundscape gap) ----
            self.use_ivae = getattr(cfg, "use_ivae", False)
            if self.use_ivae:
                self.prior_net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * L))
            # ---- E2: Perch-label-space distillation (the "latent ↔ Perch label space" idea).
            #     Auxiliary head from the latent that predicts Perch's full 14795 protohead output;
            #     distilled on every window (labelled or not), so the latent internalizes Perch's cross-class
            #     knowledge and inherits detection of classes our labels don't have (frogs, not-in-Perch tail). ----
            self.use_perch_distill = getattr(cfg, "use_perch_distill", False)
            if self.use_perch_distill:
                self.distill_head = nn.Linear(L, cfg.perch_logits_dim)                 # (L,) -> (14795,)

        # ---- E1: optional Perch-style prototype-max head (cos-sim → max-over-regions → Σ_k w·sim_k + b) ----
        self.head_type = getattr(cfg, "head_type", "query")
        if self.head_type == "prototype":
            K = cfg.num_prototypes
            self.prototypes = nn.Parameter(torch.randn(cfg.num_classes, K, d) * (d ** -0.5))   # (C, K, d) per-class prototype bank
            self.proto_w = nn.Parameter(torch.full((cfg.num_classes, K), 1.0 / K))             # equal-weight init over K
            self.proto_b = nn.Parameter(torch.zeros(cfg.num_classes))                          # per-class bias
            self.proto_scale = nn.Parameter(torch.tensor(10.0))                                # learnable temperature (CLIP-style):
            # cos-sim is bounded ±1 → naïvely the BCE logits cap at ~±Σw ≈ ±1 and the model can't separate
            # positives/negatives. proto_scale * max_sim gives the dynamic range BCE needs; learnable so it tunes.

    def encode(self, spatial, hour, site, month, logits=None):
        """64 Perch spatial tokens -> contextual token features H (B, 64, d). If `use_perch_input` and
        `logits` are given, prepend `perch_proj(logits)` as a context token (BERT-CLS-style) — the encoder
        attention sees Perch's classification alongside the spatial features + metadata, and the output
        drops the context token to keep downstream shapes (B, 64, d) compatible."""
        h = self.spatial_proj(spatial) + self.spatial_pos.unsqueeze(0)
        if self.use_meta:
            h = h + (self.hour_emb(hour) + self.site_emb(site) + self.month_emb(month)).unsqueeze(1)
        if self.use_perch_input and logits is not None:
            perch_tok = self.perch_proj(logits).unsqueeze(1)                       # (B, 1, d)
            H = self.encoder(torch.cat([perch_tok, h], dim=1))                     # (B, 65, d)
            return H[:, 1:]                                                        # drop ctx -> (B, 64, d)
        return self.encoder(h)

    def _perch_prior(self, logits):
        g = logits[:, self.perch_col] * self.perch_mask.unsqueeze(0)               # (B, 234) covered protohead logits
        return g * self.prior_scale.unsqueeze(0)

    def classify(self, H, logits):
        if self.head_type == "prototype":
            return self._classify_prototype(H, logits)
        return self._classify_query(H, logits)

    def _classify_query(self, H, logits):
        """Cross-attention Query2Label head (the original): class queries attend over tokens → weighted sum."""
        B = H.shape[0]
        q = self.class_queries.unsqueeze(0).expand(B, -1, -1)                       # (B, 234, d)
        z = self.decoder(q, H)                                                      # queries attend over tokens
        y = (z * self.cls_w.unsqueeze(0)).sum(-1) + self.cls_b                      # (B, 234) per-class logit
        if self.use_perch_prior:
            y = y + self._perch_prior(logits)
        return y

    def _classify_prototype(self, H, logits):
        """Perch-style prototype-max head: cos-sim(prototype, token) → max over tokens → Σ_k w·sim_k + b.
        max-over-regions = "does class c's signature appear ANYWHERE in the clip" (translation/duration invariant
        — a built-in domain-shift prior); cos-sim = magnitude-invariant (faint calls count); K prototypes/class
        = multiple call-types."""
        H_n = F.normalize(H, dim=-1)                                                # (B, 64, d) unit-norm tokens
        P_n = F.normalize(self.prototypes, dim=-1)                                  # (C, K, d) unit-norm prototypes
        sim = torch.einsum('btd,ckd->btck', H_n, P_n)                                # (B, 64, C, K) per-token cos-sim ∈ [-1,1]
        max_sim = sim.max(dim=1).values * self.proto_scale                           # (B, C, K) scaled to BCE-usable range
        y = (max_sim * self.proto_w.unsqueeze(0)).sum(-1) + self.proto_b             # (B, C) weighted avg over K + bias
        if self.use_perch_prior:
            y = y + self._perch_prior(logits)
        return y

    def orthogonality_loss(self):
        """Perch's within-class prototype-orthogonality penalty (diversifies the K call-type prototypes):
        ||P_c P_c^T − I||_F^2 averaged over classes; 0 when prototypes are pairwise orthogonal."""
        if self.head_type != "prototype":
            return torch.zeros((), device=self.spatial_proj.weight.device)
        P_n = F.normalize(self.prototypes, dim=-1)                                  # (C, K, d)
        gram = torch.einsum('ckd,cmd->ckm', P_n, P_n)                                # (C, K, K)
        I = torch.eye(P_n.size(1), device=P_n.device).unsqueeze(0)
        return (gram - I).pow(2).mean()

    def forward(self, spatial, logits, hour, site, month):
        """Inference/eval path -> 234 logits (deterministic: uses the latent mean when VAE is on)."""
        H = self.encode(spatial, hour, site, month, logits=logits)
        if not self.use_vae:
            return self.classify(H, logits)
        mu = self.to_latent(H).chunk(2, -1)[0]
        return self.classify(self.from_latent(mu), logits)

    def forward_train(self, spatial, logits, hour, site, month):
        """Training path. Returns (logits, recon, mu, logvar); recon/mu/logvar are None when VAE is off."""
        H = self.encode(spatial, hour, site, month, logits=logits)
        if not self.use_vae:
            return self.classify(H, logits), None, None, None
        mu, logvar = self.to_latent(H).chunk(2, -1)                                # (B, 64, L)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        Hd = self.from_latent(z)                                                   # (B, 64, d)
        recon = self.recon_head(Hd)                                                # (B, 64, spatial_dim)
        return self.classify(Hd, logits), recon, mu, logvar

    def recon_only(self, spatial, hour, site, month, logits=None):
        """Unsupervised path for UNLABELLED soundscapes (Phase 2b): encode -> VAE -> reconstruct the
        Perch tokens. `logits` (Perch's output) is needed only if `use_perch_input` for the encoder context."""
        H = self.encode(spatial, hour, site, month, logits=logits)
        mu, logvar = self.to_latent(H).chunk(2, -1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        recon = self.recon_head(self.from_latent(z))
        return recon, mu, logvar

    def gmm_means(self):
        """Phase 3a: the (num_classes + 1, L) component means of the latent prior — one per class, tied to the
        class-query anchors (so the latent is pulled to cluster by class), plus a background component. The KL
        to this label-restricted mixture is computed in the trainer (it needs the batch labels)."""
        cm = self.class_prior_mean(self.class_queries)                             # (C, L) class component means
        return torch.cat([cm, self.bg_prior_mean.unsqueeze(0)], 0)                 # (C+1, L)

    def prior_params(self, hour, site, month):
        """Phase 4 iVAE: per-window metadata-conditioned prior p(z|u)=N(mu_p(u), diag exp lv_p(u)).
        Returns (mu_p, logvar_p), each (B, L); the trainer broadcasts them over the 64 tokens for the KL."""
        u = self.hour_emb(hour) + self.site_emb(site) + self.month_emb(month)      # (B, d) metadata code
        return self.prior_net(u).chunk(2, -1)

    def distill_from_latent(self, mu, pool="mean"):
        """E2 Perch-label-space distillation: pool the per-token latent mean and predict Perch's protohead
        logits (14795-d). Trained with MSE in the trainer on every window's actual Perch output, so the latent
        is forced to encode Perch's full cross-class label space — robust to missing/aliased labels."""
        if pool == "max":
            z = mu.max(dim=1).values                                               # (B, L)
        else:
            z = mu.mean(dim=1)                                                     # (B, L)
        return self.distill_head(z)                                                 # (B, 14795)
