"""Source prediction head (Perch 2.0 style).

Each recording is its own class. The model must predict which recording
a 5s window came from. This is instance discrimination — two different
crops from the same 30s file should be recognized as "same source."

Forces the model to learn what's distinctive about each recording,
which is the bird's vocalization pattern.

Uses a low-rank projection (Perch's LowRankHead) because N_recordings
is large (~28K). Only active during training — returns zeros at inference.

Applied with stop_gradient on the embedding — doesn't steer backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourcePredictionHead(nn.Module):
    """Low-rank source prediction head.

    feat_dim → Dense(rank) → Dense(n_recordings)

    Training only: at eval, returns zeros (not useful for inference).
    Uses stop_gradient on input features (Perch 2.0 style).
    """

    def __init__(self, in_features: int, n_recordings: int,
                 rank: int = 128, dropout: float = 0.3,
                 stop_gradient: bool = False):
        super().__init__()
        self.n_recordings = n_recordings
        self.stop_gradient = stop_gradient
        self.projection = nn.Linear(in_features, rank)
        self.classifier = nn.Linear(rank, n_recordings, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, train: bool = True) -> torch.Tensor:
        """
        Args:
            features: (B, feat_dim) global-average-pooled backbone features
            train: if False, returns zeros (head is training-only)

        Returns:
            (B, n_recordings) logits for softmax cross-entropy
        """
        if not train:
            return torch.zeros(features.shape[0], self.n_recordings,
                               device=features.device)

        if self.stop_gradient:
            features = features.detach()

        features = self.dropout(features)
        proj = self.projection(features)
        return self.classifier(proj)


def build_recording_index(df, soundscape_dir: str = None) -> dict:
    """Build filename → recording_id mapping for ALL files.

    Includes train_audio files from df AND soundscape files from disk.

    Args:
        df: training DataFrame with 'filename' column
        soundscape_dir: path to train_soundscapes/ (optional)

    Returns:
        dict: filename → int id (0 to N-1)
    """
    from pathlib import Path

    filenames = sorted(df["filename"].unique().tolist())

    # Add soundscape filenames
    if soundscape_dir:
        ss_dir = Path(soundscape_dir)
        ss_files = sorted(f.name for f in ss_dir.glob("*.ogg"))
        filenames = filenames + [f for f in ss_files if f not in set(filenames)]

    return {f: i for i, f in enumerate(filenames)}
