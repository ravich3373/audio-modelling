#!/usr/bin/env python3
"""Create a stable train/val split for soundscape labels.

Holds out ~20% of labeled soundscape files, stratified by recording site,
so both train and val contain samples from each site.

The val set is NEVER used in training — it's our local proxy for the
held-out val soundscape evaluation.

Run once:
    python scripts/create_soundscape_split.py

Outputs:
    data/soundscape_train.csv  — used for joint training (replaces train_soundscapes_labels.csv)
    data/soundscape_val.csv    — used for validation only (eval_soundscape.py, trainer.py)

Seed is fixed at 42 for reproducibility.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    data_dir = Path("data")
    ssl = pd.read_csv(data_dir / "train_soundscapes_labels.csv").drop_duplicates()
    print(f"Deduplicated: {len(ssl)} segments from {ssl.filename.nunique()} files")

    # Parse recording site from filename
    ssl["site"] = ssl["filename"].str.extract(r"_(S\d+)_")

    # Stratified split: ~20% of files per site go to TRAIN, rest to val
    # We want a large val set (50 files) and small train set (16 files)
    # because we have plenty of train_audio for training but need
    # a robust soundscape validation signal
    np.random.seed(42)
    train_files = []
    for site in sorted(ssl["site"].unique()):
        site_files = sorted(ssl[ssl.site == site]["filename"].unique())
        n_train = max(1, int(len(site_files) * 0.2))
        chosen = np.random.choice(site_files, size=n_train, replace=False)
        train_files.extend(chosen)
        print(f"  Site {site}: {len(site_files)} files, {n_train} for training")

    ssl_train = ssl[ssl.filename.isin(train_files)].drop(columns=["site"])
    ssl_val = ssl[~ssl.filename.isin(train_files)].drop(columns=["site"])

    # Species coverage check
    def get_species(df):
        species = set()
        for labels in df["primary_label"]:
            for l in str(labels).split(";"):
                species.add(l.strip())
        return species

    train_sp = get_species(ssl_train)
    val_sp = get_species(ssl_val)

    print(f"\nTrain: {ssl_train.filename.nunique()} files, {len(ssl_train)} segments, "
          f"{len(train_sp)} species")
    print(f"Val:   {ssl_val.filename.nunique()} files, {len(ssl_val)} segments, "
          f"{len(val_sp)} species")
    print(f"Val-only species: {val_sp - train_sp}")

    # Save
    ssl_train.to_csv(data_dir / "soundscape_train.csv", index=False)
    ssl_val.to_csv(data_dir / "soundscape_val.csv", index=False)
    print(f"\nSaved: data/soundscape_train.csv, data/soundscape_val.csv")


if __name__ == "__main__":
    main()
