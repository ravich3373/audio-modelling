"""Automated post-training analysis for any DLVM/perch_decoder experiment.

For an experiment dir, produces `analysis.md` with:
  1. Best metrics summary (ss_auc, mosaic_auc, full_auc)
  2. Per-class AUC on ss_val at best epoch — top-15 / bottom-15
  3. For the bottom-15 classes: focal_eval AUC vs ss_val AUC + the DOMAIN-SHIFT gap
     (focal mosaic positives > ss_val positives → domain shift; both low → label noise/capability)
  4. Comparison to baseline's bottom-15: which classes IMPROVED with this recipe
  5. Per-class summary of α gate state if LEVM (uses model.residual_gate_logit)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


def _per_class_auc(preds: np.ndarray, targs: np.ndarray) -> np.ndarray:
    """AUC per class; NaN where target has only one class."""
    aucs = np.full(targs.shape[1], np.nan)
    for c in range(targs.shape[1]):
        if (targs[:, c] > 0).any() and (targs[:, c] < 1).any():
            aucs[c] = roc_auc_score(targs[:, c], preds[:, c])
    return aucs


def _load_ss_preds(exp_dir: Path, epoch: int):
    p = exp_dir / "epochs" / f"epoch_{epoch:03d}" / "ss_preds.npz"
    if not p.exists(): return None, None
    z = np.load(p)
    return z["preds"], z["targets"]


def _infer_focal_mosaic(model, device, bs: int = 512,
                        bundle_dir: str = "experiments/perch_eval/mosaic_eval"):
    """Run model on the v1 focal-mosaic eval bundle — returns (preds, targs)."""
    from src.perch_decoder.dataset import UNKNOWN_HOUR
    d = Path(bundle_dir)
    if not (d / "spatial.npy").exists():
        return None, None
    sp = np.load(d / "spatial.npy", mmap_mode="r")
    lg = np.load(d / "logits.npy", mmap_mode="r")
    lb = np.load(d / "labels.npy").astype(np.float32)
    M = len(lb)
    unk_h = torch.full((bs,), UNKNOWN_HOUR, dtype=torch.long, device=device)
    unk = torch.zeros(bs, dtype=torch.long, device=device)
    model.eval()
    preds_all = []
    with torch.no_grad():
        for i in range(0, M, bs):
            j = min(M, i + bs)
            spi = torch.as_tensor(np.asarray(sp[i:j]), dtype=torch.float32, device=device)
            lgi = torch.as_tensor(np.asarray(lg[i:j]), dtype=torch.float32, device=device)
            bsi = j - i
            p = torch.sigmoid(model(spi, lgi, unk_h[:bsi], unk[:bsi], unk[:bsi])).float().cpu().numpy()
            preds_all.append(p)
    return np.concatenate(preds_all), lb


def write_analysis(exp_dir: Path, model=None, device=None,
                   class_map_csv: str = "experiments/perch_eval/class_map.csv",
                   baseline_exp: str = "dlvm_e0_vae50",
                   topk: int = 15):
    """Write analysis.md in exp_dir. If model+device passed, also runs focal-mosaic AUC.

    Returns the analysis dict (also saved as analysis.json)."""
    exp_dir = Path(exp_dir)
    cmap = pd.read_csv(class_map_csv).sort_values("our_id").reset_index(drop=True)
    name = cmap.common_name.values
    taxon = cmap.class_name.values
    perch_col = cmap.perch_class_id.values

    # 1. Best metrics
    best_metric = {}
    bm_p = exp_dir / "best_metric.json"
    if bm_p.exists():
        best_metric = json.loads(bm_p.read_text())
    best_ep = best_metric.get("epoch", -1)
    history = json.loads((exp_dir / "history.json").read_text()) if (exp_dir / "history.json").exists() else []

    # 2. Per-class ss_val AUC at best epoch
    ss_preds, ss_targs = _load_ss_preds(exp_dir, best_ep)
    ss_aucs = _per_class_auc(ss_preds, ss_targs) if ss_preds is not None else None

    # 3. focal-mosaic AUC (optional — only if model+device given)
    fm_aucs = None
    if model is not None and device is not None:
        try:
            fm_preds, fm_targs = _infer_focal_mosaic(model, device)
            if fm_preds is not None:
                fm_aucs = _per_class_auc(fm_preds, fm_targs)
                fm_npos = fm_targs.sum(axis=0).astype(int)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[analysis] focal-mosaic inference failed (non-fatal): {e}")
            fm_aucs = None

    # 4. Baseline ss_val per-class for comparison
    baseline_ss_aucs = None
    baseline_path = Path("experiments_hdd") / baseline_exp
    if baseline_path.exists():
        bbm = json.loads((baseline_path / "best_metric.json").read_text())
        bss, bsst = _load_ss_preds(baseline_path, bbm.get("epoch", -1))
        if bss is not None:
            baseline_ss_aucs = _per_class_auc(bss, bsst)

    # 5. Format the markdown
    lines = [f"# Analysis — `{exp_dir.name}`\n\n"]
    # Headline metrics
    lines.append("## Best metrics\n\n")
    if best_metric:
        for k, v in best_metric.items():
            lines.append(f"- **{k}**: {v}\n")
    else:
        lines.append("- best_metric.json missing\n")
    lines.append("\n")

    # Trajectory snapshot
    if history:
        lines.append("## Trajectory (key epochs)\n\n")
        lines.append("| ep | loss | ss_auc | mosaic_auc | full_auc | sel |\n")
        lines.append("|---:|-----:|-------:|-----------:|---------:|----:|\n")
        snap = sorted({h["epoch"] for h in history if h["epoch"] in
                       (0, max(0, len(history)//4 - 1), len(history)//2 - 1,
                        max(0, 3*len(history)//4 - 1), len(history) - 1)})
        idx = {h["epoch"]: h for h in history}
        for e in snap:
            h = idx[e]
            fmt = lambda v: ("—" if v is None else f"{v:.4f}")
            lines.append(f"| {e} | {h.get('train_loss', 0):.3f} | "
                         f"{fmt(h.get('ss_auc'))} | {fmt(h.get('mosaic_auc'))} | "
                         f"{fmt(h.get('full_auc'))} | {fmt(h.get('select'))} |\n")
        lines.append("\n")

    # Per-class top-15 / bottom-15 on ss_val
    if ss_aucs is not None:
        valid = ~np.isnan(ss_aucs)
        order = np.argsort(ss_aucs[valid])
        valid_idx = np.where(valid)[0]
        bot = valid_idx[order[:topk]]
        top = valid_idx[order[-topk:][::-1]]
        npos_ss = ss_targs.sum(axis=0).astype(int)

        lines.append(f"## Top-{topk} classes by ss_val AUC (at best epoch {best_ep})\n\n")
        lines.append("| our_id | class | taxon | ss_auc | n_pos_ss | baseline ss_auc | Δ |\n")
        lines.append("|---:|---|---|---:|---:|---:|---:|\n")
        for c in top:
            b_auc = baseline_ss_aucs[c] if baseline_ss_aucs is not None else np.nan
            d = ss_aucs[c] - b_auc if not np.isnan(b_auc) else np.nan
            d_s = "—" if np.isnan(d) else f"{d:+.3f}"
            b_s = "—" if np.isnan(b_auc) else f"{b_auc:.3f}"
            lines.append(f"| {c} | {name[c]} | {taxon[c]} | {ss_aucs[c]:.3f} | "
                         f"{npos_ss[c]} | {b_s} | {d_s} |\n")
        lines.append("\n")

        lines.append(f"## Bottom-{topk} classes by ss_val AUC (at best epoch {best_ep})\n\n")
        lines.append("| our_id | class | taxon | ss_auc | n_pos_ss | baseline ss_auc | Δ | focal_eval_auc | focal n_pos | **domain gap** |\n")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for c in bot:
            b_auc = baseline_ss_aucs[c] if baseline_ss_aucs is not None else np.nan
            d = ss_aucs[c] - b_auc if not np.isnan(b_auc) else np.nan
            d_s = "—" if np.isnan(d) else f"{d:+.3f}"
            b_s = "—" if np.isnan(b_auc) else f"{b_auc:.3f}"
            fm = fm_aucs[c] if fm_aucs is not None else np.nan
            fm_s = "—" if np.isnan(fm) else f"{fm:.3f}"
            fm_n = int(fm_npos[c]) if (fm_aucs is not None) else 0
            gap = fm - ss_aucs[c] if not np.isnan(fm) else np.nan
            gap_s = "—" if np.isnan(gap) else f"{gap:+.3f}"
            # Tag: if domain gap > 0.20, mark as domain-shift dominated
            tag = " **🔥 domain-shift**" if (not np.isnan(gap) and gap > 0.20) else (
                  " ⚠️ capability" if (not np.isnan(fm) and fm < 0.7) else "")
            lines.append(f"| {c} | {name[c]} | {taxon[c]} | {ss_aucs[c]:.3f} | "
                         f"{npos_ss[c]} | {b_s} | {d_s} | {fm_s} | {fm_n} | {gap_s}{tag} |\n")
        lines.append("\n")

    # 6. Per-class improvement summary (which classes did this recipe IMPROVE vs baseline)
    if baseline_ss_aucs is not None and ss_aucs is not None:
        delta = ss_aucs - baseline_ss_aucs
        both_valid = ~np.isnan(delta) & ~np.isnan(ss_aucs)
        improved = np.where(both_valid & (delta > 0.05))[0]
        worsened = np.where(both_valid & (delta < -0.05))[0]
        lines.append(f"## Classes improved by ≥+0.05 vs baseline `{baseline_exp}`\n\n")
        if len(improved):
            lines.append("| our_id | class | this ss_auc | baseline ss_auc | Δ |\n")
            lines.append("|---:|---|---:|---:|---:|\n")
            for c in improved[np.argsort(-delta[improved])][:20]:
                lines.append(f"| {c} | {name[c]} | {ss_aucs[c]:.3f} | "
                             f"{baseline_ss_aucs[c]:.3f} | {delta[c]:+.3f} |\n")
        else:
            lines.append("(none reached the +0.05 threshold)\n")
        lines.append("\n")
        lines.append(f"## Classes worsened by ≥−0.05 vs baseline\n\n")
        if len(worsened):
            lines.append("| our_id | class | this ss_auc | baseline ss_auc | Δ |\n")
            lines.append("|---:|---|---:|---:|---:|\n")
            for c in worsened[np.argsort(delta[worsened])][:20]:
                lines.append(f"| {c} | {name[c]} | {ss_aucs[c]:.3f} | "
                             f"{baseline_ss_aucs[c]:.3f} | {delta[c]:+.3f} |\n")
        else:
            lines.append("(none)\n")
        lines.append("\n")

    # 7. Targeted check: the 3 anomaly classes (Striated Heron / Red Junglefowl / Buff-necked Ibis)
    if ss_aucs is not None and fm_aucs is not None:
        lines.append("## Domain-shift watchlist: the 3 anomaly classes\n\n")
        lines.append("These had focal_eval ≫ ss_val gaps in the baseline. Did this recipe close the gap?\n\n")
        lines.append("| class | this focal_auc | this ss_auc | this gap | baseline gap (approx) |\n")
        lines.append("|---|---:|---:|---:|---:|\n")
        for c in [206, 165, 94]:
            ss = ss_aucs[c]; fm = fm_aucs[c]
            gap = fm - ss if (not np.isnan(fm) and not np.isnan(ss)) else float("nan")
            # Approx baseline gap from memory of cross-eval audit (June 2)
            base_gap = {206: 0.094, 165: 0.352, 94: 0.391}[c]
            ss_s = "—" if np.isnan(ss) else f"{ss:.3f}"
            fm_s = "—" if np.isnan(fm) else f"{fm:.3f}"
            gap_s = "—" if np.isnan(gap) else f"{gap:+.3f}"
            lines.append(f"| {name[c]} | {fm_s} | {ss_s} | {gap_s} | +{base_gap:.3f} |\n")
        lines.append("\n")

    (exp_dir / "analysis.md").write_text("".join(lines))

    # Save the per-class data as JSON for downstream use
    out_json = {
        "best_metric": best_metric,
        "best_epoch": best_ep,
        "ss_per_class_auc": ss_aucs.tolist() if ss_aucs is not None else None,
        "fm_per_class_auc": fm_aucs.tolist() if fm_aucs is not None else None,
        "baseline_ss_per_class_auc": baseline_ss_aucs.tolist() if baseline_ss_aucs is not None else None,
    }
    (exp_dir / "analysis.json").write_text(json.dumps(out_json, indent=2))
    print(f"[analysis] wrote {exp_dir/'analysis.md'} ({len(lines)} lines)")
    return out_json
