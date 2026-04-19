#!/usr/bin/env python3
"""Build two consolidated artifacts for the Perch extraction:

  class_map.csv      our_id(0-233) <-> primary_label <-> scientific/common/class name
                     <-> perch_class_id (logit column in Perch's 14795; -1 if uncovered)

  windows.csv        one row per extracted 5s window, in the SAME order as the
                     concatenated shard tensors (emb/logits/spatial), keyed by row_id:
                     row, row_id, win_idx, source, filename, start_sec, site, hour,
                     month, year, fold, n_present, present_our_ids/codes/names
  windows_multihot.npy   (N, 234) uint8 ground-truth, row-aligned with windows.csv

Row alignment: windows.csv row i  ==  multihot[i]  ==  emb[i]/logits[i]/spatial[i]
(concatenate shards in sorted filename order to reproduce). Run in `audio dataset` env.
"""
import re, glob
from pathlib import Path
import numpy as np, pandas as pd
import sys; sys.path.insert(0, ".")
from src.utils import get_label_mapping

ED = Path("experiments/perch_eval")
label2idx, idx2label = get_label_mapping("data"); C = len(label2idx)
tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str}).set_index("primary_label")
pmap = pd.read_csv(ED / "perch_label_map.csv", dtype={"primary_label": str}).set_index("primary_label")

# ---------- class_map.csv ----------
rows = []
for oid in range(C):
    code = idx2label[oid]
    t = tax.loc[code] if code in tax.index else None
    rows.append({
        "our_id": oid, "primary_label": code,
        "scientific_name": (t["scientific_name"] if t is not None else ""),
        "common_name": (t["common_name"] if t is not None else ""),
        "class_name": (t["class_name"] if t is not None else ""),
        "perch_class_id": int(pmap.loc[code, "perch_col"]) if code in pmap.index else -1,
    })
cm = pd.DataFrame(rows)
cm.to_csv(ED / "class_map.csv", index=False)
print(f"class_map.csv: {len(cm)} classes | perch-covered: {(cm.perch_class_id >= 0).sum()} | "
      f"by taxon: {cm.class_name.value_counts().to_dict()}")

# ---------- windows table (shard-concat order) ----------
rid, widx, st = [], [], []
for s in sorted(glob.glob(str(ED / "shards/shard_*.npz"))):
    z = np.load(s); rid.append(z["row_id"]); widx.append(z["win_idx"]); st.append(z["start_sec"])
rid = np.concatenate(rid); widx = np.concatenate(widx); st = np.concatenate(st)
man = pd.read_csv(ED / "manifest.csv").set_index("row_id")
sub = man.loc[rid].reset_index()                       # one row per window, in rid order

fname = sub.filepath.map(lambda p: Path(p).name)
ex = fname.str.extract(r'_S(\d+)_(\d{8})_(\d{6})')      # soundscape filename fields
site = np.where(ex[0].notna(), "S" + ex[0].fillna(""), "")
hour = pd.to_numeric(ex[2].str[:2], errors="coerce").fillna(-1).astype(int)
month = pd.to_numeric(ex[1].str[4:6], errors="coerce").fillna(-1).astype(int)
year = pd.to_numeric(ex[1].str[:4], errors="coerce").fillna(-1).astype(int)

MH = np.zeros((len(rid), C), np.uint8)
ids_col, codes_col, names_col, npres = [], [], [], []
for i, lab in enumerate(sub.labels.astype(str).values):
    codes = [l for l in lab.split(";") if l in label2idx]
    ids = [label2idx[l] for l in codes]
    MH[i, ids] = 1
    ids_col.append(";".join(map(str, ids)))
    codes_col.append(";".join(codes))
    names_col.append(";".join(tax.loc[l, "common_name"] if l in tax.index else l for l in codes))
    npres.append(len(ids))

win = pd.DataFrame({
    "row": np.arange(len(rid)), "row_id": rid, "win_idx": widx,
    "source": sub.source.values, "filename": fname.values,
    "filepath": sub.filepath.values, "start_sec": st,
    "site": site, "hour": hour.values, "month": month.values, "year": year.values,
    "fold": sub.fold.values, "n_present": npres,
    "present_our_ids": ids_col, "present_codes": codes_col, "present_names": names_col,
})
win.to_csv(ED / "windows.csv", index=False)
np.save(ED / "windows_multihot.npy", MH)
print(f"windows.csv: {len(win)} windows | sources {win.source.value_counts().to_dict()}")
print(f"windows_multihot.npy: {MH.shape} uint8 | mean present/window: {MH.sum(1).mean():.2f}")
print(f"sites: {sorted(set(win.site)-{''})} | hours: {sorted(set(win.hour)-{-1})}")
print("alignment: windows.csv row i == windows_multihot[i] == emb/logits/spatial[i] (sorted-shard concat)")
