"""DINO self-distillation for audio representation learning.

Pre-trains the backbone to learn general-purpose audio features
without labels. After pre-training, the backbone is fine-tuned
with the SED classification head for species identification.

Reference: Caron et al., "Emerging Properties in Self-Supervised
Vision Transformers" (DINO), ICCV 2021.
"""

from .config import DINOConfig
from .head import DINOHead
from .loss import DINOLoss
from .trainer import run_dino_pretraining
