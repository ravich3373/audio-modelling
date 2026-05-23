#!/usr/bin/env python3
"""Dump Perch 2.0's learned prototype-head weights for warm-starting our head.

Perch's prototype head is per-class: prototypes (14795, 1536, 4) + kernel (14795,4)
+ bias (14795,). We save these plus Perch's class order (scientific names) so the
eval can copy Perch's 4 prototypes into our 234-class head for the species we
share by name (experiment 6b). Run in the `perch` env.

Outputs (experiments/perch_eval/):
  perch_prototypes.npy  (14795, 1536, 4)
  perch_kernel.npy      (14795, 4)        [if found]
  perch_bias.npy        (14795,)          [if found]
  perch_classes.npy     (14795,) scientific names, row-aligned with the above
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import glob
from pathlib import Path
import numpy as np, tensorflow as tf
from perch_hoplite.zoo import model_configs

ED = Path("experiments/perch_eval"); ED.mkdir(parents=True, exist_ok=True)
m = model_configs.load_model_by_name("perch_v2")
classes = np.array([s.strip() for s in m.class_list["labels"].classes])
NCLS = len(classes)
print(f"Perch classes: {NCLS}")

sm_dir = str(m.model_path)
varpath = os.path.join(sm_dir, "variables", "variables")
vs = tf.train.list_variables(varpath)


def find(shape):
    hits = [n for n, sh in vs if tuple(sh) == shape]
    return hits


proto_names = find((NCLS, 1536, 4))
assert proto_names, f"no prototype tensor (… ,1536,4) found among {len(vs)} vars"
protos = tf.train.load_variable(varpath, proto_names[0])
np.save(ED / "perch_prototypes.npy", protos.astype(np.float16))
print(f"prototypes {protos.shape} <- {proto_names[0]}")

for shape, fname in [((NCLS, 4), "perch_kernel.npy"), ((NCLS,), "perch_bias.npy")]:
    names = find(shape)
    if names:
        v = tf.train.load_variable(varpath, names[0])
        np.save(ED / fname, v.astype(np.float32))
        print(f"{fname} {tuple(v.shape)} <- {names[0]}")
    else:
        print(f"{fname}: not found (head will re-init this — fine)")

np.save(ED / "perch_classes.npy", classes)
# sanity: prototypes should be roughly unit-norm-ish per (class,proto) along the 1536 dim
pn = np.linalg.norm(protos.astype(np.float32), axis=1)   # (14795,4)
print(f"prototype norms along embed dim: mean={pn.mean():.3f} (per class,proto)")
print(f"wrote perch_prototypes/classes to {ED}")
