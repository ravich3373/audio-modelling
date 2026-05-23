#!/usr/bin/env python3
"""Run end-of-training diagnostics (Tests 1-3 + per-class decomposition) on a finished Perch-decoder
run, standalone. The trainer runs this automatically at the end of training; use this to (re)analyze an
existing run. Reuses experiments_hdd/<run>/{config.json,best_model.pt}.

  python scripts/perch_decoder_diagnose.py --run pd_rt_alleval            # GPU 0
  python scripts/perch_decoder_diagnose.py --run pd_rt_alleval --gpu -1   # CPU (no GPU contention)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    ap.add_argument("--output_dir", default="experiments_hdd")
    args = ap.parse_args()

    import torch
    from src.perch_decoder import PerchDecoderConfig
    from src.perch_decoder.dataset import PerchFeatureStore
    from src.perch_decoder.diagnostics import run_diagnostics

    exp = Path(args.output_dir) / args.run
    cfg = PerchDecoderConfig.load(exp / "config.json")
    device = torch.device(f"cuda:{args.gpu}" if (args.gpu >= 0 and torch.cuda.is_available()) else "cpu")
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=False)
    sd = torch.load(exp / "best_model.pt", map_location=device)
    R = run_diagnostics(cfg, store, sd, device, exp)
    print(json.dumps(R, indent=2))
    print(f"\n-> wrote {exp}/diagnostics.md")


if __name__ == "__main__":
    main()
