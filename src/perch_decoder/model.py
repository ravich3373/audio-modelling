"""Transformer-decoder model over frozen Perch 2.0 features.

Query2Label / ML-Decoder style (Ridnik et al., arXiv:2111.12933): learnable per-class
queries cross-attend to a memory of input tokens, then a per-class head produces logits.

Memory tokens (per 5s window):
  - 64 spatial tokens  : Perch spatial_embedding (16x4x1536) -> Linear -> d_model  (+ learned grid pos)
  - 1 perch-logit token: protohead 14795-vector -> MLP -> d_model        (if use_perch_logits)
  - hour/site/month     : categorical embeddings -> d_model                (if use_metadata)
Each token also gets a learned TYPE embedding.

Optional Perch prior: the covered classes' Perch logits added to the output with a
learned per-class scale (the 31 missing classes contribute 0).
"""
import numpy as np
import torch
import torch.nn as nn

# token type ids
T_SPATIAL, T_LOGIT, T_HOUR, T_SITE, T_MONTH = 0, 1, 2, 3, 4
HOUR_VOCAB = 25     # 0..23 + unknown(24)
MONTH_VOCAB = 13    # 1..12 + unknown(0)


class PerchDecoder(nn.Module):
    def __init__(self, cfg, num_sites: int, perch_col: np.ndarray):
        """num_sites: size of the site vocab (incl. unknown=0).
        perch_col: (num_classes,) int, Perch logit column per class or -1 if missing."""
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # ---- input projections ----
        self.spatial_proj = nn.Linear(cfg.spatial_dim, d)
        self.spatial_pos = nn.Parameter(torch.zeros(cfg.n_spatial_tokens, d))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        self.type_emb = nn.Embedding(5, d)

        if cfg.use_perch_logits:
            self.logit_proj = nn.Sequential(
                nn.Linear(cfg.perch_logits_dim, d), nn.GELU(), nn.Linear(d, d))
        if cfg.use_metadata:
            self.hour_emb = nn.Embedding(HOUR_VOCAB, d)
            self.site_emb = nn.Embedding(num_sites, d)
            self.month_emb = nn.Embedding(MONTH_VOCAB, d)
        self.in_drop = nn.Dropout(cfg.proj_dropout)

        # ---- transformer ----
        if cfg.n_encoder_layers > 0:
            enc = nn.TransformerEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
                                             activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(enc, cfg.n_encoder_layers)
        else:
            self.encoder = None
        dec = nn.TransformerDecoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, cfg.n_decoder_layers)

        # ---- per-class queries + head ----
        self.class_queries = nn.Parameter(torch.zeros(cfg.num_classes, d))
        nn.init.trunc_normal_(self.class_queries, std=0.02)
        self.cls_w = nn.Parameter(torch.zeros(cfg.num_classes, d))
        nn.init.trunc_normal_(self.cls_w, std=0.02)
        self.cls_b = nn.Parameter(torch.zeros(cfg.num_classes))

        # ---- optional Perch prior (gather covered logits) ----
        self.use_perch_prior = cfg.use_perch_prior
        if cfg.use_perch_prior:
            col = np.where(perch_col >= 0, perch_col, 0).astype(np.int64)
            self.register_buffer("prior_col", torch.from_numpy(col))
            self.register_buffer("prior_mask", torch.from_numpy((perch_col >= 0).astype(np.float32)))
            self.prior_scale = nn.Parameter(torch.zeros(cfg.num_classes))  # starts at 0 -> learns

    def forward(self, spatial, perch_logits, hour, site, month):
        """spatial (B,64,1536); perch_logits (B,14795); hour/site/month (B,) long."""
        B = spatial.size(0)
        dev = spatial.device
        toks, type_ids = [], []

        s = self.spatial_proj(spatial) + self.spatial_pos.unsqueeze(0)   # (B,64,d)
        toks.append(s); type_ids += [T_SPATIAL] * self.cfg.n_spatial_tokens
        if self.cfg.use_perch_logits:
            toks.append(self.logit_proj(perch_logits).unsqueeze(1)); type_ids.append(T_LOGIT)
        if self.cfg.use_metadata:
            toks.append(self.hour_emb(hour).unsqueeze(1)); type_ids.append(T_HOUR)
            toks.append(self.site_emb(site).unsqueeze(1)); type_ids.append(T_SITE)
            toks.append(self.month_emb(month).unsqueeze(1)); type_ids.append(T_MONTH)

        mem = torch.cat(toks, dim=1)                                     # (B,L,d)
        type_ids = torch.tensor(type_ids, device=dev).unsqueeze(0)       # (1,L)
        mem = mem + self.type_emb(type_ids)
        mem = self.in_drop(mem)
        if self.encoder is not None:
            mem = self.encoder(mem)

        q = self.class_queries.unsqueeze(0).expand(B, -1, -1)            # (B,C,d)
        h = self.decoder(q, mem)                                         # (B,C,d)
        logits = (h * self.cls_w.unsqueeze(0)).sum(-1) + self.cls_b      # (B,C)

        if self.use_perch_prior:
            prior = perch_logits[:, self.prior_col] * self.prior_mask    # (B,C), 0 for missing
            logits = logits + self.prior_scale * prior
        return logits
