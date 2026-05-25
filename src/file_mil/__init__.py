"""File-level Multi-Instance Learning paradigm.

Reuses src/dlvm/ model + Perch features; only changes the dataset (group by file) and
the loss (aggregate window predictions to file-level, compare to primary+secondary
multi-hot file label).
"""
from .dataset import FileBatchDataset
from .loss import MILLoss

__all__ = ["FileBatchDataset", "MILLoss"]
