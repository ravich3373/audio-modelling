import os
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_label_mapping(data_dir: str = "data"):
    tax = pd.read_csv(Path(data_dir) / "taxonomy.csv")
    labels = sorted(tax.primary_label.astype(str).tolist())
    label2idx = {lbl: i for i, lbl in enumerate(labels)}
    idx2label = {i: lbl for lbl, i in label2idx.items()}
    return label2idx, idx2label


def create_folds(data_dir: str = "data", n_folds: int = 5, seed: int = 42):
    train = pd.read_csv(Path(data_dir) / "train.csv")
    train["primary_label"] = train["primary_label"].astype(str)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train, train["primary_label"])):
        train.loc[val_idx, "fold"] = fold

    fold_path = Path(data_dir) / "train_folds.csv"
    train.to_csv(fold_path, index=False)
    print(f"Saved folds to {fold_path}")
    return train


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
