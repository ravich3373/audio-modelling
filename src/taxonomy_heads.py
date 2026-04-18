"""Auxiliary taxonomy classification heads (Perch 2.0 style).

Predicts at multiple taxonomy levels simultaneously:
  - Species (234 classes) — main head
  - Genus (~161 classes) — coarser, helps rare species
  - Class (5: Aves, Amphibia, Insecta, Mammalia, Reptilia) — coarsest

Benefits:
  - Rare species get indirect supervision through genus/class heads
  - Zero-shot species: can't predict species, but can predict genus
  - Regularization: multiple objectives prevent overfitting

stop_gradient option (Perch 2.0): taxonomy heads don't steer the backbone,
they're "free riders" on the backbone features.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


class TaxonomyHeads(nn.Module):
    """Auxiliary genus + class heads on top of pooled backbone features."""

    def __init__(self, in_features: int, taxonomy_path: str = "data/taxonomy.csv",
                 species_label2idx: dict = None, stop_gradient: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.stop_gradient = stop_gradient

        tax = pd.read_csv(taxonomy_path)
        tax["genus"] = tax["scientific_name"].str.split().str[0]

        # Build genus mapping
        genus_list = sorted(tax["genus"].unique())
        self.genus2idx = {g: i for i, g in enumerate(genus_list)}
        self.n_genus = len(genus_list)

        # Build class mapping
        class_list = sorted(tax["class_name"].unique())
        self.class2idx = {c: i for i, c in enumerate(class_list)}
        self.n_class = len(class_list)

        # Build species → genus and species → class lookup
        # species_label2idx maps primary_label → species index (0-233)
        self.species_to_genus = {}  # species_idx → genus_idx
        self.species_to_class = {}  # species_idx → class_idx

        if species_label2idx:
            for _, row in tax.iterrows():
                label = str(row.primary_label)
                if label in species_label2idx:
                    sp_idx = species_label2idx[label]
                    self.species_to_genus[sp_idx] = self.genus2idx[row.genus]
                    self.species_to_class[sp_idx] = self.class2idx[row.class_name]

        # Heads
        self.genus_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, self.n_genus),
        )
        self.class_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, self.n_class),
        )

    def species_labels_to_taxonomy(self, species_labels: torch.Tensor) -> dict:
        """Convert species multi-hot labels to genus and class multi-hot labels.

        Args:
            species_labels: (B, 234) multi-hot species labels

        Returns:
            dict with 'genus': (B, n_genus), 'class': (B, n_class)
        """
        B = species_labels.shape[0]
        device = species_labels.device

        genus_labels = torch.zeros(B, self.n_genus, device=device)
        class_labels = torch.zeros(B, self.n_class, device=device)

        # For each active species, set corresponding genus and class
        active = species_labels.nonzero(as_tuple=False)  # (N, 2) — [batch, species]
        for b, sp in active:
            sp_idx = sp.item()
            if sp_idx in self.species_to_genus:
                genus_labels[b, self.species_to_genus[sp_idx]] = 1.0
            if sp_idx in self.species_to_class:
                class_labels[b, self.species_to_class[sp_idx]] = 1.0

        return {"genus": genus_labels, "class": class_labels}

    def forward(self, features: torch.Tensor) -> dict:
        """Forward pass on pooled backbone features.

        Args:
            features: (B, C) global-average-pooled backbone features

        Returns:
            dict with 'genus': (B, n_genus), 'class': (B, n_class) logits
        """
        if self.stop_gradient:
            features = features.detach()

        return {
            "genus": self.genus_head(features),
            "class": self.class_head(features),
        }
