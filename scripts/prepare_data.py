#!/usr/bin/env python3
"""Prepare data: create fold splits and verify label mappings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import create_folds, get_label_mapping


def main():
    data_dir = "data"

    # Create fold splits
    df = create_folds(data_dir, n_folds=5, seed=42)
    print(f"\nFold distribution:")
    print(df.fold.value_counts().sort_index())

    # Label mapping
    label2idx, idx2label = get_label_mapping(data_dir)
    print(f"\nTotal labels: {len(label2idx)}")
    print(f"First 10: {dict(list(label2idx.items())[:10])}")

    # Check species with no training data
    train_species = set(df.primary_label.astype(str).unique())
    all_species = set(label2idx.keys())
    missing = all_species - train_species
    print(f"\nSpecies with NO training data ({len(missing)}):")
    for s in sorted(missing):
        print(f"  {s}")


if __name__ == "__main__":
    main()
