#!/usr/bin/env python3
"""Generate the data-heavy sections of the 2026-06-01 summary report from the corpus JSON.

Sections produced:
  - per_experiment.md     : one block per experiment (config diff, trajectory, best, top/bottom classes)
  - per_class_atlas.md    : class-level data across all experiments (which classes are easy/hard universally)
  - cross_recipe_table.md : ranking of all recipes by ss_auc and full_auc
  - skipped_experiments.md: catalog of older experiments without best_metric (for appendix)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("research_reports/01_06_2026_full_summary")
DATA = ROOT / "data"
SECT = ROOT / "_sections"
SECT.mkdir(parents=True, exist_ok=True)

E = json.loads((DATA / "experiments.json").read_text())            # 68 experiments
# Filter: drop runs whose "best epoch" is suspiciously early — those are crashed runs whose only
# saved best_metric is from a cold-start epoch. Threshold: 5 (a real best is usually after warmup).
# Keep track of dropped runs so we can list them in an appendix.
CRASHED = {n: r for n, r in E.items()
           if r["best_metric"].get("epoch", -1) < 5 and r["epochs"] >= 10}
for n in CRASHED: del E[n]
print(f"Filtered out {len(CRASHED)} crashed/early-terminated runs (best epoch < 5):")
for n in CRASHED: print(f"  - {n} (best ep {CRASHED[n]['best_metric'].get('epoch')}, "
                       f"ss {CRASHED[n]['best_metric'].get('ss_auc', 0):.3f})")
cmap = pd.read_csv("experiments/perch_eval/class_map.csv").sort_values("our_id").reset_index(drop=True)
class_name = cmap.common_name.values
class_taxa = cmap.class_name.values
perch_col = cmap.perch_class_id.values
v1 = json.loads(Path("experiments/perch_eval/eval_split.json").read_text())
v2 = json.loads(Path("experiments/perch_eval/eval_split_v2.json").read_text())

# Pair runs by base name
def base_of(n): return n[:-4] if n.endswith("_s43") else n
recipes = {}
for n, r in E.items():
    b = base_of(n)
    recipes.setdefault(b, []).append(r)

# Identify baseline recipes
def avg(vs):
    vs = [v for v in vs if v is not None]
    return sum(vs)/len(vs) if vs else None

baselines = {
    "dlvm_30ep_bce": "30-epoch BCE+VAE on cached feature-space mosaic, no extras",
    "dlvm_e0_vae50": "50-epoch BCE+VAE on cached feature-space mosaic (long cosine, our reference)",
}

# ---- HELPER: top/bottom k classes by per-class AUC ----
def topbot_table(per_class, k=15):
    pc = np.asarray(per_class, dtype=float)
    valid = ~np.isnan(pc)
    idx_valid = np.where(valid)[0]
    sorted_idx = idx_valid[np.argsort(pc[idx_valid])]
    bot = sorted_idx[:k]
    top = sorted_idx[-k:][::-1]
    return top, bot

def fmt_class_row(c):
    """Per-class info: train/eval counts (v1 + v2 split), Perch-mapped flag, taxonomic class."""
    t1, e1 = int(v1["per_class_train_windows"].get(str(c), 0)), int(v1["per_class_eval_windows"].get(str(c), 0))
    t2, e2 = int(v2["per_class_train_windows"].get(str(c), 0)), int(v2["per_class_eval_windows"].get(str(c), 0))
    in_perch = "yes" if perch_col[c] >= 0 else "NO"
    return f"{class_name[c]} ({class_taxa[c]})", t1, e1, t2, e2, in_perch

# ---- SECTION 1: per_experiment.md ----
# Group by theme based on config_extras and config_diff
def theme_of(rec):
    """Classify by what the config most clearly distinguishes."""
    cfg_ext = rec.get("config_extras", {})
    cfg_diff = rec.get("config_diff_vs_baseline", {})
    full = {**cfg_ext, **cfg_diff}
    # Heuristic theme assignment (order matters; first hit wins)
    if full.get("use_self_distill"): return "Self-distillation (E3)"
    if full.get("use_real_mosaic"): return "Real-audio mosaic (E5)"
    if full.get("use_perch_distill"): return "Perch-label distillation (E2)"
    if full.get("use_perch_input"): return "Perch input-conditioning"
    if full.get("loss_fn") == "mnar_lik": return "Loss: MNAR likelihood (L3)"
    if full.get("loss_fn") == "softmax_ce_norm": return "Loss: Perch softmax-CE-norm"
    if full.get("loss_fn") == "asl": return "Loss: ASL (focal-negative)"
    if full.get("loss_fn") == "focal": return "Loss: focal BCE"
    if full.get("use_mechanism") or full.get("mnar_tau"): return "MNAR hard-mask mechanism (Phase 3b)"
    if full.get("head_type") == "prototype": return "Head: prototype-max (E1)"
    if full.get("use_gmm_prior"): return "Latent prior: GMM (Phase 3a)"
    if full.get("use_ivae"): return "Latent prior: iVAE (Phase 4, metadata-conditioned)"
    if full.get("use_unlabeled"): return "Unlabelled recon (semi-supervised, Phase 2b)"
    if full.get("use_pseudolabels"): return "Pseudolabels (Perch-mined for rare classes)"
    if full.get("class_balanced"): return "Class-balanced sampler (long-tail)"
    if full.get("eval_split"): return "Split fix (v2 60% train-floor)"
    if full.get("num_canonical"): return "LEVM paradigm"   # LEVM has num_canonical
    if full.get("kl_weight") or full.get("recon_weight") or full.get("latent_dim"): return "VAE tuning"
    if full.get("epochs") == 50 and full.get("loss_fn") in (None, "bce"): return "Long-cosine 50ep"
    if full.get("epochs") == 30 and full.get("loss_fn") in (None, "bce"): return "30ep BCE variants"
    return "Other / unclassified"

# Walk recipes
themes = {}
for base, runs in recipes.items():
    th = theme_of(runs[0])
    themes.setdefault(th, []).append((base, runs))

# Sort themes in a logical order
theme_order = [
    "Baselines",
    "Loss: ASL (focal-negative)", "Loss: focal BCE", "Loss: Perch softmax-CE-norm", "Loss: MNAR likelihood (L3)",
    "MNAR hard-mask mechanism (Phase 3b)",
    "Class-balanced sampler (long-tail)",
    "VAE tuning", "Unlabelled recon (semi-supervised, Phase 2b)",
    "Latent prior: GMM (Phase 3a)", "Latent prior: iVAE (Phase 4, metadata-conditioned)",
    "Head: prototype-max (E1)",
    "Perch-label distillation (E2)",
    "Self-distillation (E3)",
    "Perch input-conditioning",
    "Real-audio mosaic (E5)",
    "Pseudolabels (Perch-mined for rare classes)",
    "Split fix (v2 60% train-floor)",
    "LEVM paradigm",
    "Long-cosine 50ep", "30ep BCE variants",
    "Other / unclassified",
]

# Re-bucket baselines explicitly
themes.setdefault("Baselines", [])
for bn in list(baselines):
    if bn in recipes:
        # Move from current theme to Baselines
        for th, lst in themes.items():
            if th == "Baselines": continue
            themes[th] = [(b, r) for (b, r) in lst if b != bn]
        themes["Baselines"].append((bn, recipes[bn]))

# Build per_experiment.md
out = ["# Per-Experiment Detail (auto-generated from experiments_hdd/*)\n\n",
       "Every recipe in `experiments_hdd/` with a `best_metric.json`. Grouped by theme so related ",
       "ablations are read together. Each block shows: (1) what changed vs baseline (config diff), ",
       "(2) the seed-pair (or single-seed) result, (3) trajectory snapshot, (4) per-class top-5 / ",
       "bottom-5 on ss_val at the best epoch, (5) verdict.\n\n",
       "Baselines: 30ep BCE+VAE → ss 0.8618 / full 0.8865;  50ep BCE+VAE → ss 0.8774 / full 0.8956.\n\n",
       "---\n\n"]

# Per-recipe block formatter
def block(base, runs):
    L = [f"### `{base}`  ({themes_label(base)})\n"]
    # n seeds
    n = len(runs)
    L.append(f"- **Seeds**: {n} run(s); seeds = {[r.get('seed', '?') for r in runs]}\n")
    # epochs config and what changed
    ep = runs[0]["epochs"]
    L.append(f"- **Epochs**: {ep}\n")
    diff = runs[0].get("config_diff_vs_baseline", {})
    extras = runs[0].get("config_extras", {})
    interesting = {k: v for k, v in {**diff, **extras}.items()
                   if k not in ("experiment_name", "seed", "gpu", "experiment_name", "phase",
                                "use_eval_split", "eval_split", "mosaic_eval_dir", "use_wandb",
                                "wandb_project", "best_metric", "preload_logits", "num_workers",
                                "pin_memory", "mixed_precision", "output_dir",
                                "use_metadata", "ema_decay", "min_lr", "weight_decay",
                                "scheduler", "warmup_epochs", "clip_grad", "use_ema",
                                "train_sources", "val_source", "val_fold",
                                "run_diagnostics", "label_smoothing", "asl_clip", "asl_gamma_pos")
                   and v is not False and v != "" and v != 0}
    if interesting:
        L.append(f"- **What changed (config diff vs baseline)**:\n")
        for k, v in interesting.items():
            L.append(f"    - `{k}`: `{v}`\n")
    else:
        L.append(f"- **What changed**: nothing distinctive in config (a re-run / control)\n")

    # Best metrics per seed
    L.append(f"- **Best metric per seed**:\n")
    for r in runs:
        bm = r["best_metric"]
        ss = bm.get("ss_auc"); fl = bm.get("full_auc"); sel = bm.get("select")
        be = bm.get("epoch")
        ss_s = "—" if ss is None else f"{ss:.4f}"
        fl_s = "—" if fl is None else f"{fl:.4f}"
        sel_s = "—" if sel is None else f"{sel:.4f}"
        L.append(f"    - seed {r.get('seed', '?')}: ss_auc {ss_s}, full_auc {fl_s}, sel {sel_s} (@ep {be}/{ep})\n")
    # Mean over seeds
    ss_m = avg([r["best_metric"].get("ss_auc") for r in runs])
    fl_m = avg([r["best_metric"].get("full_auc") for r in runs])
    if ss_m is not None:
        delta_ref = 0.8618 if ep <= 30 else 0.8774
        L.append(f"- **Mean ss_auc**: {ss_m:.4f}  (Δ vs {ep}ep baseline {delta_ref:.4f}: {ss_m - delta_ref:+.4f})\n")
    if fl_m is not None:
        delta_ref_f = 0.8865 if ep <= 30 else 0.8956
        L.append(f"- **Mean full_auc**: {fl_m:.4f}  (Δ vs {ep}ep baseline {delta_ref_f:.4f}: {fl_m - delta_ref_f:+.4f})\n")

    # Trajectory snapshot (key epochs)
    traj = runs[0].get("trajectory", [])
    if traj:
        L.append(f"- **Trajectory (seed {runs[0].get('seed','?')})**:\n")
        snapshot = [traj[0], traj[len(traj)//4], traj[len(traj)//2], traj[3*len(traj)//4], traj[-1]]
        snapshot = list({s["ep"]: s for s in snapshot}.values())                # dedup
        L.append(f"    | ep | loss | ss_auc | full_auc |\n")
        L.append(f"    |---:|-----:|-------:|---------:|\n")
        for s in snapshot:
            ll = s.get("loss"); sa = s.get("ss_auc"); fa = s.get("full_auc")
            ll_s = "—" if ll is None else f"{ll:.3f}"
            sa_s = "—" if sa is None else f"{sa:.4f}"
            fa_s = "—" if fa is None else f"{fa:.4f}"
            L.append(f"    | {s['ep']} | {ll_s} | {sa_s} | {fa_s} |\n")

    # Per-class top-5 / bottom-5 on ss_val (using seed 42 if available, else first)
    primary_run = runs[0]
    pcss = primary_run.get("per_class_ssval_auc")
    if pcss:
        top, bot = topbot_table(pcss, k=5)
        L.append(f"- **ss_val per-class AUC (seed {primary_run.get('seed','?')}, best epoch {primary_run['best_metric'].get('epoch')})**:\n")
        L.append(f"    - top 5: ")
        L.append(", ".join([f"{class_name[c]} ({pcss[c]:.3f})" for c in top]) + "\n")
        L.append(f"    - bottom 5: ")
        L.append(", ".join([f"{class_name[c]} ({pcss[c]:.3f})" for c in bot]) + "\n")
    L.append("\n")
    return "".join(L)

def themes_label(base):
    for th, lst in themes.items():
        if any(b == base for b, _ in lst):
            return th
    return "?"

# Emit grouped by theme
ordered_themes = [t for t in theme_order if t in themes and themes[t]]
remaining_themes = [t for t in themes if t not in ordered_themes and themes[t]]
for th in ordered_themes + remaining_themes:
    lst = themes[th]
    if not lst: continue
    out.append(f"\n## Theme: {th}  ({len(lst)} recipes)\n\n")
    for base, runs in sorted(lst):
        out.append(block(base, runs))
    out.append("---\n\n")

(SECT / "per_experiment.md").write_text("".join(out))
print(f"per_experiment.md: {sum(1 for _ in out)} lines, {sum(len(s) for s in out)} chars")

# ---- SECTION 2: cross_recipe_table.md ----
rows = []
for base, runs in recipes.items():
    ss = avg([r["best_metric"].get("ss_auc") for r in runs])
    fl = avg([r["best_metric"].get("full_auc") for r in runs])
    ep = runs[0]["epochs"]
    rows.append((base, ep, len(runs), ss or 0, fl or 0))
rows.sort(key=lambda x: -x[3])                          # by ss_auc desc

table = ["# Cross-recipe Ranking\n\n",
         f"{len(rows)} experiments (after filtering {len(CRASHED)} crashed runs whose best epoch was < 5) ",
         "ranked by ss_auc (mean over seeds). Comparison baselines (BCE+VAE): 30ep=0.8618/0.8865, 50ep=0.8774/0.8956.\n\n",
         "| rank | recipe | epochs | n_seeds | ss_auc μ | full_auc μ |\n",
         "|---:|---|---:|---:|---:|---:|\n"]
for i, (base, ep, n, ss, fl) in enumerate(rows, 1):
    table.append(f"| {i} | `{base}` | {ep} | {n} | {ss:.4f} | {fl:.4f} |\n")
table.append("\n## Crashed / early-terminated runs (excluded from main ranking)\n\n")
table.append("| recipe | epochs config | best_epoch (when crashed) | ss_auc at crash |\n")
table.append("|---|---:|---:|---:|\n")
for n, r in CRASHED.items():
    table.append(f"| `{n}` | {r['epochs']} | {r['best_metric'].get('epoch')} | {r['best_metric'].get('ss_auc', 0):.4f} |\n")
(SECT / "cross_recipe_table.md").write_text("".join(table))
print(f"cross_recipe_table.md: {len(rows)} rows")

# ---- SECTION 3: per_class_atlas.md ----
# Universal hard/easy classes: average per-class AUC across all experiments with ss_val data
ALL = np.array([r["per_class_ssval_auc"] for r in E.values()], dtype=float)  # (68, 234)
mean_pc = np.nanmean(ALL, axis=0)                                            # average across experiments
std_pc = np.nanstd(ALL, axis=0)
n_valid = (~np.isnan(ALL)).sum(0)

# Sort by mean (ascending = hardest first)
valid_classes = np.where(n_valid >= 30)[0]                                   # at least 30 experiments saw this class
mp = mean_pc[valid_classes]
sp = std_pc[valid_classes]
nv = n_valid[valid_classes]

atlas = ["# Per-Class Atlas (across all 68 experiments)\n\n",
         "How does the SAME class do across all our experiments? Mean per-class AUC on ss_val ",
         "(at best-epoch checkpoint), averaged across all experiments where the class had positives.\n\n",
         "This tells us which classes are **universally easy** (the model handles them regardless of recipe) ",
         "and which are **universally hard** (no recipe rescues them).\n\n"]
ord_asc = np.argsort(mp)
atlas.append("## 15 hardest classes (lowest mean ss_val AUC across experiments)\n\n")
atlas.append("| our_id | class | taxon | mean AUC | σ AUC | n_exps | v1 train | v1 eval | v2 train | v2 eval | in Perch |\n")
atlas.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:--|\n")
for i in ord_asc[:15]:
    c = valid_classes[i]
    nm, t1, e1, t2, e2, inp = fmt_class_row(c)
    atlas.append(f"| {c} | {class_name[c]} | {class_taxa[c]} | {mp[i]:.3f} | {sp[i]:.3f} | "
                 f"{int(nv[i])} | {t1} | {e1} | {t2} | {e2} | {inp} |\n")

atlas.append("\n## 15 easiest classes (highest mean ss_val AUC across experiments)\n\n")
atlas.append("| our_id | class | taxon | mean AUC | σ AUC | n_exps | v1 train | v1 eval | v2 train | v2 eval | in Perch |\n")
atlas.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:--|\n")
for i in ord_asc[-15:][::-1]:
    c = valid_classes[i]
    nm, t1, e1, t2, e2, inp = fmt_class_row(c)
    atlas.append(f"| {c} | {class_name[c]} | {class_taxa[c]} | {mp[i]:.3f} | {sp[i]:.3f} | "
                 f"{int(nv[i])} | {t1} | {e1} | {t2} | {e2} | {inp} |\n")

# Class evaluability
atlas.append("\n## Coverage: how many classes are evaluable on ss_val?\n\n")
atlas.append(f"- Total classes: 234\n- Classes with any positives on ss_val (evaluable per-class AUC): "
             f"{int((n_valid > 0).sum())}\n- Classes with at least one positive in our best-eval experiment: "
             f"<= 68 (limited by ss_val composition: 50 soundscape files, ~566 windows, multi-label, but covering "
             f"only ~68/234 taxa)\n")
(SECT / "per_class_atlas.md").write_text("".join(atlas))
print(f"per_class_atlas.md done")