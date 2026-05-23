#!/usr/bin/env python3
"""Build the manifest of audio clips/windows to embed with Perch 2.0.

Output: experiments/perch_eval/manifest.parquet — one row per unit of work.

Two window modes:
  - "auto"  (train_audio): start_sec = -1; the extractor loads the whole file
            and picks up to --k_windows peak-energy 5s windows.
  - "fixed" (soundscapes): start_sec set from the labeled 5s segment; one window.

Labels are stored as ';'-joined primary_label strings; the eval script turns
them into 234-d multi-hot targets via src.utils.get_label_mapping.

Run in the `audio dataset` env (pure pandas/soundfile). No Perch dependency.
"""
import argparse
from pathlib import Path
import pandas as pd


def hhmmss_to_sec(s: str) -> float:
    h, m, sec = str(s).split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/perch_eval/manifest.csv")
    args = ap.parse_args()

    data = Path(args.data_dir)
    rows = []

    # --- train_audio: one row per recording, windowing deferred to extractor ---
    tf = pd.read_csv(data / "train_folds.csv")
    ta_dir = data / "train_audio"
    for r in tf.itertuples(index=False):
        sec = getattr(r, "secondary_labels", "")
        sec = "" if (pd.isna(sec) or sec in ("[]", "['']")) else str(sec)
        rows.append({
            "source": "train_audio",
            "filepath": str(ta_dir / r.filename),
            "window_mode": "auto",
            "start_sec": -1.0,
            "labels": str(r.primary_label),          # multi-hot built in eval
            "secondary_labels_raw": sec,
            "fold": int(r.fold),
            "inat_taxon_id": str(r.inat_taxon_id),
        })

    # --- soundscapes: one row per labeled 5s window ---
    ss_dir = data / "train_soundscapes"
    for src, csv in [("ss_train", "soundscape_train.csv"),
                     ("ss_val", "soundscape_val.csv")]:
        df = pd.read_csv(data / csv).drop_duplicates()
        for r in df.itertuples(index=False):
            rows.append({
                "source": src,
                "filepath": str(ss_dir / r.filename),
                "window_mode": "fixed",
                "start_sec": hhmmss_to_sec(r.start),
                "labels": str(r.primary_label),       # already ';'-joined multi-label
                "secondary_labels_raw": "",
                "fold": -1,
                "inat_taxon_id": "",
            })

    man = pd.DataFrame(rows)
    man.insert(0, "row_id", range(len(man)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(args.out, index=False)

    print(f"wrote {args.out}: {len(man)} rows")
    print(man.groupby("source").size().to_string())
    print("window_mode counts:", man.window_mode.value_counts().to_dict())


if __name__ == "__main__":
    main()
