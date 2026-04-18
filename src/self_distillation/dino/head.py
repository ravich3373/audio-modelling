"""DINO projection head.

Maps backbone features to the self-distillation space.
Architecture: MLP with GELU → L2 normalize → weight-normalized last layer.

Directly adapted from facebookresearch/dino/vision_transformer.py DINOHead.
"""

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_


class DINOHead(nn.Module):
    """Projection head: backbone_dim → hidden → bottleneck → L2 norm → out_dim.

    Args:
        in_dim: backbone output dimension (e.g., 1280 for EfficientNetV2-S)
        out_dim: prototype dimension (4096 or 65536 in DINO paper)
        hidden_dim: MLP hidden layer width
        bottleneck_dim: dimension before L2 normalization
        n_layers: number of MLP layers (including first and bottleneck)
        use_bn: whether to use BatchNorm in hidden layers
        norm_last_layer: weight-normalize last layer with frozen norm
    """

    def __init__(self, in_dim: int, out_dim: int = 4096,
                 hidden_dim: int = 2048, bottleneck_dim: int = 256,
                 n_layers: int = 3, use_bn: bool = False,
                 norm_last_layer: bool = True):
        super().__init__()

        if n_layers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

        self.apply(self._init_weights)

        # Weight-normalized last layer (projects from bottleneck to prototype space)
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)
        nn.utils.parametrizations.weight_norm(self.last_layer, name="weight")
        if norm_last_layer:
            # Freeze the norm (magnitude) — only direction is learnable
            for p in self.last_layer.parametrizations.weight.parameters():
                if p.shape == (1,) or p.shape == ():  # the 'g' parameter
                    p.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        return x
