"""End-of-training diagnostics for the Perch-decoder — explains a plateaued mosaic macro-AUC.

Every per-set analysis is run on BOTH the held-out **eval** mosaic and a held-IN **train-probe** mosaic,
so each question is answered as a train-vs-eval comparison (not a single scalar):

  Test 1 (overfit?)         eval macro-AUC vs train-probe macro-AUC.
  Test 2 (faint positives)  gain-gated AUC + score-by-gain, on eval AND train. If faint positives score low
                            on TRAIN too -> an information/feature (low-SNR) limit; if low only on eval -> a
                            generalization gap. (NOT a label to threshold: rank metric, faint calls are valid.)
  Test 3 (feature ceiling)  Perch-protohead-alone vs decoder, on eval AND train; + a linear probe on the
                            frozen embedding. Can a simple readout already hit the plateau?
  + per-class decomposition (AUC by frequency / in-Perch / taxon; worst classes) on eval AND train.

Writes <run>/diagnostics.{json,md}. Called by the trainer at end-of-run, or via scripts/perch_decoder_diagnose.py.
Degrades gracefully if provenance (gains / train_probe) is absent.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .model import PerchDecoder
from .dataset import UNKNOWN_HOUR, load_eval_exclude


def _per_class_auc(preds, labels, cols=None):
    """Per-class AUC for classes that have both a positive and a negative; returns dict {class: auc}."""
    cs = range(labels.shape[1]) if cols is None else cols
    out = {}
    for c in cs:
        p = labels[:, c]
        if 0 < p.sum() < len(p):
            out[int(c)] = float(roc_auc_score(p, preds[:, c]))
    return out


def _macro(auc_dict):
    return float(np.mean(list(auc_dict.values()))) if auc_dict else 0.0


@torch.no_grad()
def _decoder_preds(model, sp, lg, device, bs=512):
    """Decoder sigmoid preds from precomputed features (focal-mosaic meta = unknown)."""
    M = len(sp)
    h = torch.full((M,), UNKNOWN_HOUR, dtype=torch.long, device=device)
    z = torch.zeros(M, dtype=torch.long, device=device)
    out = []
    for i in range(0, M, bs):
        j = min(M, i + bs)
        spi = torch.as_tensor(np.asarray(sp[i:j]), dtype=torch.float32, device=device)
        lgi = torch.as_tensor(np.asarray(lg[i:j]), dtype=torch.float32, device=device)
        out.append(torch.sigmoid(model(spi, lgi, h[i:j], z[i:j], z[i:j])).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _eval_rows(model, store, rows, device, bs=512):
    """Model preds + labels on CACHED rows (e.g. real soundscape windows), using their REAL site/hour/month."""
    rows = np.asarray(rows)
    sp = np.stack([store.spatial(int(r)) for r in rows]); lg = np.stack([store.logit(int(r)) for r in rows])
    lb = np.stack([store.label(int(r)) for r in rows])
    h = torch.as_tensor(store.hour_idx[rows], dtype=torch.long, device=device)
    s = torch.as_tensor(store.site_idx[rows], dtype=torch.long, device=device)
    m = torch.as_tensor(store.month_idx[rows], dtype=torch.long, device=device)
    preds = []
    for i in range(0, len(rows), bs):
        j = min(len(rows), i + bs)
        spi = torch.as_tensor(sp[i:j], dtype=torch.float32, device=device)
        lgi = torch.as_tensor(lg[i:j], dtype=torch.float32, device=device)
        preds.append(torch.sigmoid(model(spi, lgi, h[i:j], s[i:j], m[i:j])).float().cpu().numpy())
    return np.concatenate(preds), lb


def _linear_probe(cfg, store, ev_sp, ev_labels, device, n_train=40000, steps=300):
    """Feature ceiling: a single Linear(1536->234) on the pooled Perch embedding (mean of the 64 spatial
    tokens), trained on held-in rows, evaluated on the given mosaic set. What a *linear* readout can do."""
    ex = load_eval_exclude(cfg)
    pool = np.where(store.win.source.isin(cfg.train_sources).values)[0]
    if ex is not None:
        pool = np.setdiff1d(pool, ex)
    rng = np.random.default_rng(0)
    samp = rng.choice(pool, size=min(n_train, len(pool)), replace=False)
    Xtr = torch.tensor(np.stack([store.spatial(int(r)).mean(0) for r in samp]), device=device)
    Ytr = torch.tensor(np.stack([store.label(int(r)) for r in samp]), dtype=torch.float32, device=device)
    Xev = torch.tensor(np.asarray(ev_sp).mean(1).astype(np.float32), device=device)
    lin = torch.nn.Linear(Xtr.shape[1], ev_labels.shape[1]).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr), Ytr).backward()
        opt.step()
    pe = torch.sigmoid(lin(Xev)).detach().cpu().numpy()
    return _macro(_per_class_auc(pe, ev_labels))


# ---- per-set analyses (run on BOTH eval and train-probe) ----

def _gain_analysis(preds, labels, gains):
    """Gating-AUC sweep + score-by-gain table for one mosaic set (no verdict; set-agnostic)."""
    gpos = gains[(labels == 1) & (gains > 0)]
    sweep = {}                                                # gate present-positives by gain percentile
    for p in (0, 25, 50, 75):
        t = float(np.percentile(gpos, p)); a = []
        for c in range(labels.shape[1]):
            pos = (labels[:, c] == 1) & (gains[:, c] >= t); neg = labels[:, c] == 0
            if pos.sum() and neg.sum():
                a.append(roc_auc_score(labels[pos | neg, c], preds[pos | neg, c]))
        sweep[f"p{p}"] = {"thr": round(t, 4), "auc": round(float(np.mean(a)), 4) if a else None, "classes": len(a)}
    valid = [s["auc"] for s in sweep.values() if s["auc"] is not None and s["classes"] > 100]
    lift = round(max(valid) - sweep["p0"]["auc"], 4) if valid else 0.0
    gp = gains[labels == 1]; spos = preds[labels == 1]        # direct view: score vs gain for present positives
    edges = np.quantile(gp, [0, .25, .5, .75, 1.0]); bins = []
    for i in range(4):
        sel = (gp >= edges[i]) & ((gp < edges[i + 1]) if i < 3 else (gp <= edges[i + 1]))
        bins.append({"gain_lo": round(float(edges[i]), 3), "gain_hi": round(float(edges[i + 1]), 3),
                     "n": int(sel.sum()), "mean": round(float(spos[sel].mean()), 3),
                     "median": round(float(np.median(spos[sel])), 3)})
    neg = preds[labels == 0]
    return {"gain_gated_macro_auc": sweep, "lift": lift,
            "score_by_gain": {"positive_bins": bins,
                              "negatives": {"n": int(neg.size), "mean": round(float(neg.mean()), 3),
                                            "median": round(float(np.median(neg)), 3)},
                              "corr_gain_score": round(float(np.corrcoef(gp, spos)[0, 1]), 3)}}


def _perch_alone(logits, labels, dec_auc, store):
    """Perch protohead-alone macro-AUC vs the decoder on the same (Perch-known) classes, for one set."""
    pcol = store.perch_col; lg_arr = np.asarray(logits)
    covered = [c for c in range(labels.shape[1]) if pcol[c] >= 0 and 0 < labels[:, c].sum() < len(labels)]
    perch = _macro({c: roc_auc_score(labels[:, c], lg_arr[:, pcol[c]]) for c in covered})
    dsame = _macro({c: dec_auc[c] for c in covered if c in dec_auc})
    return {"perch_alone": round(perch, 4), "decoder_same_classes": round(dsame, 4), "gap": round(dsame - perch, 4)}


def _decompose(dec_auc, labels, store):
    cmap = store.cmap.sort_values("our_id").reset_index(drop=True)
    name = cmap.common_name.fillna(cmap.primary_label.astype(str)).values
    taxon = cmap.class_name.fillna("Unknown").values
    npos = labels.sum(0); in_perch = store.perch_col >= 0
    by_taxon = {}
    for c, a in dec_auc.items():
        by_taxon.setdefault(str(taxon[c]), []).append(a)
    return {"auc_pctiles": [round(float(np.percentile(list(dec_auc.values()), q)), 3) for q in (5, 25, 50, 75, 95)],
            "macro_in_perch": round(_macro({c: a for c, a in dec_auc.items() if in_perch[c]}), 4),
            "macro_not_in_perch": round(_macro({c: a for c, a in dec_auc.items() if not in_perch[c]}), 4),
            "macro_by_taxon": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_taxon.items())},
            "worst_15": [{"our_id": c, "name": str(name[c]), "auc": round(a, 4), "n_pos": int(npos[c]),
                          "in_perch": bool(in_perch[c]), "taxon": str(taxon[c])}
                         for c, a in sorted(dec_auc.items(), key=lambda kv: kv[1])[:15]]}


def _frequency_analysis(cfg, store, eval_dec_auc, n_bins=10):
    """Long-tail: raw per-class train frequency (5s-clip count, no aug) vs the EMPIRICAL effective exposure
    after the actual sampling + mosaic recipe (simulated for one epoch at the label level), and whether
    per-class eval AUC tracks frequency. Empirical (not an analytic factor) so it auto-reflects mosaic
    params, the row pool, and any future resampling done by changing the training rows. NOTE: assumes
    uniform primary sampling (current). If a weighted/oversampling sampler is added, draw the primary index
    `i` from that sampler in the loop below instead of iterating each row once."""
    from scipy.stats import betabinom
    MH = np.load(Path(cfg.feat_dir) / "windows_multihot.npy").astype(np.uint8)
    win = store.win
    ex = load_eval_exclude(cfg)
    tmask = win.source.isin(cfg.train_sources).values.copy()
    if ex is not None:
        tmask[ex] = False
    train_rows = np.where(tmask)[0]
    MHt = MH[train_rows]                                              # (N, C) labels of the training pool
    raw = MHt.sum(0).astype(int)                                     # raw 5s-window count per class (no aug)
    valc = MH[np.where((win.source == cfg.val_source).values)[0]].sum(0).astype(int)

    # ---- simulate ONE training epoch's sampling + mosaic; count windows that contain each class ----
    N = len(train_rows)
    rng = np.random.default_rng(0)
    nsrc = betabinom(max(cfg.mosaic_max_sources - 1, 0), cfg.mosaic_beta_binomial_alpha, cfg.mosaic_beta_binomial_beta)
    fire = rng.random(N) < cfg.mosaic_prob                           # whether each window mosaics
    nextra = nsrc.rvs(size=N, random_state=rng).astype(int)          # extra sources mixed in
    mos = fire & (nextra > 0)
    eff = MHt[~mos].sum(0).astype(np.int64)                          # plain windows contribute their own labels
    for i in np.where(mos)[0]:                                       # mosaic windows: OR primary + mixed-in sources
        j = rng.integers(0, N, size=int(nextra[i]))
        eff += (MHt[i] | MHt[j].max(0))
    # eff[c] = number of training windows (this epoch) whose label includes class c, i.e. effective exposure

    cls = [c for c in eval_dec_auc if eff[c] > 0]                    # eval-scored classes that occur in training
    auc = np.array([eval_dec_auc[c] for c in cls]); fr = np.array([eff[c] for c in cls], float)
    corr = round(float(np.corrcoef(auc, np.log10(fr))[0, 1]), 3) if len(cls) > 2 else None
    bins = np.array_split(np.argsort(fr), n_bins)                    # rarest -> most frequent (by EFFECTIVE freq)
    by_bin = [{"eff_range": [int(fr[g].min()), int(fr[g].max())], "n_classes": int(len(g)),
               "mean_eval_auc": round(float(auc[g].mean()), 4)} for g in bins if len(g)]
    rp, ep, vp = raw[raw > 0], eff[eff > 0], valc[valc > 0]
    return {"n_bins": n_bins,
            "raw_train_per_class": {"min": int(rp.min()), "median": int(np.median(rp)), "max": int(rp.max()),
                                    "n_classes": int((raw > 0).sum()), "classes_under_20": int((rp < 20).sum())},
            "effective_train_per_class": {"min": int(ep.min()), "median": int(np.median(ep)), "max": int(ep.max()),
                                          "mean_effective_over_raw": round(float(eff[raw > 0].sum() / raw[raw > 0].sum()), 2)},
            "val_per_class": {"min": int(vp.min()) if vp.size else 0, "median": int(np.median(vp)) if vp.size else 0,
                              "max": int(vp.max()) if vp.size else 0, "n_classes": int((valc > 0).sum())},
            "corr_evalAUC_log_effective_freq": corr,
            "eval_auc_by_effective_freq_bin": by_bin}


def _load_set(d):
    d = Path(d)
    if not (d / "labels.npy").exists():
        return None
    g = d / "gains.npy"
    return {"sp": np.load(d / "spatial.npy", mmap_mode="r"), "lg": np.load(d / "logits.npy", mmap_mode="r"),
            "labels": np.load(d / "labels.npy"), "gains": np.load(g).astype(np.float32) if g.exists() else None}


def run_diagnostics(cfg, store, state_dict, device, out_dir, model=None):
    # `model` lets other paradigms (e.g. src/dlvm) reuse this unchanged: pass a built+loaded model with the
    # standard forward(spatial,logits,hour,site,month)->234 logits. If None, build PerchDecoder from state_dict.
    ED = Path(cfg.feat_dir)
    ev_dir = Path(cfg.mosaic_eval_dir) if cfg.mosaic_eval_dir else ED / "mosaic_eval"
    out_dir = Path(out_dir)
    if model is None:
        model = PerchDecoder(cfg, store.num_sites, store.perch_col).to(device)
        model.load_state_dict(state_dict)
    model.eval()

    R = {"sets": {}}; decs = {}
    for name, d in [("eval", ev_dir), ("train", ED / "train_probe")]:
        s = _load_set(d)
        if s is None:
            continue
        preds = _decoder_preds(model, s["sp"], s["lg"], device)
        dec = _per_class_auc(preds, s["labels"]); decs[name] = dec
        a = {"macro_auc": round(_macro(dec), 4), "n_windows": int(len(s["labels"])), "n_classes": len(dec),
             "perch_alone": _perch_alone(s["lg"], s["labels"], dec, store),
             "decomp": _decompose(dec, s["labels"], store)}
        if s["gains"] is not None:
            a["gain"] = _gain_analysis(preds, s["labels"], s["gains"])
        R["sets"][name] = a
    ev, tr = R["sets"].get("eval"), R["sets"].get("train")

    # class frequency vs performance (long tail): raw train 5s-clip counts + post-aug exposure + corr with AUC
    if "eval" in decs:
        try:
            R["frequency"] = _frequency_analysis(cfg, store, decs["eval"])
        except Exception as e:
            R["frequency_error"] = str(e)

    # domain disparity: real soundscape vs synthetic focal-mosaic, on train (ss_train) and val (ss_val) splits
    try:
        win = store.win
        dom = {"mosaic_eval_auc": ev["macro_auc"] if ev else None, "mosaic_train_auc": tr["macro_auc"] if tr else None}
        for key, src in [("ss_val", cfg.val_source), ("ss_train", "ss_train")]:
            rows = np.where((win.source == src).values)[0]
            if len(rows):
                p, l = _eval_rows(model, store, rows, device)
                dom[f"{key}_auc"] = round(_macro(_per_class_auc(p, l)), 4)
                dom[f"{key}_n"] = int(len(rows))
        R["domain"] = dom
    except Exception as e:
        R["domain_error"] = str(e)

    # Test 1 — overfit?
    if ev and tr:
        gap = round(tr["macro_auc"] - ev["macro_auc"], 4)
        R["test1"] = {"train_auc": tr["macro_auc"], "eval_auc": ev["macro_auc"], "gap": gap,
                      "verdict": "GENERALIZATION GAP -> regularize / more data / aug" if gap > 0.03
                                 else "CEILING (train≈eval) -> not overfitting"}

    # Test 2 — faint positives: information limit or generalization? (compare faint-bin score train vs eval)
    if ev and "gain" in ev and tr and "gain" in tr:
        ef = ev["gain"]["score_by_gain"]["positive_bins"][0]["mean"]
        tf = tr["gain"]["score_by_gain"]["positive_bins"][0]["mean"]
        R["test2_interpretation"] = (
            f"faint positives score ~as low on TRAIN ({tf}) as on eval ({ef}) -> the model can't lift faint "
            f"sources even on data it fit: an INFORMATION/FEATURE (low-SNR) limit, not a generalization gap"
            if tf - ef < 0.1 else
            f"faint positives score high on TRAIN ({tf}) but low on eval ({ef}) -> a GENERALIZATION gap on "
            f"faint positives (memorized on train, doesn't transfer)")

    # Test 3 — feature ceiling (linear probe on the eval set)
    try:
        R["linear_probe_auc_eval"] = round(_linear_probe(cfg, store, _load_set(ev_dir)["sp"], _load_set(ev_dir)["labels"], device), 4)
    except Exception as e:
        R["linear_probe_auc_eval"] = None; R["linear_probe_error"] = str(e)

    # convenience keys (trainer print / back-compat)
    if ev:
        R["decoder_mosaic_auc"] = ev["macro_auc"]
        R["test3"] = {"perch_protohead_alone_auc": ev["perch_alone"]["perch_alone"],
                      "linear_probe_auc": R["linear_probe_auc_eval"]}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnostics.json").write_text(json.dumps(R, indent=2))
    _write_md(R, out_dir / "diagnostics.md", cfg)
    return R


def _col2(ev_v, tr_v, fmt="{:.4f}"):
    """Format an 'eval | train' pair, handling a missing train set."""
    e = fmt.format(ev_v) if ev_v is not None else "—"
    t = fmt.format(tr_v) if tr_v is not None else "—"
    return f"{e} | {t}"


def _write_md(R, path, cfg):
    ev, tr = R["sets"].get("eval"), R["sets"].get("train")
    L = [f"# Diagnostics — {cfg.experiment_name}", "",
         "| set | macro-AUC | windows | classes |", "|---|---|---|---|"]
    for nm, s in R["sets"].items():
        L.append(f"| {nm} | {s['macro_auc']:.4f} | {s['n_windows']} | {s['n_classes']} |")
    L += [""]

    L += ["## Test 1 — overfit?"]
    t1 = R.get("test1")
    L += [f"- train {t1['train_auc']:.4f} vs eval {t1['eval_auc']:.4f} → gap {t1['gap']:+.4f} → **{t1['verdict']}**"
          if t1 else "- skipped: no train_probe/ (rebuild eval with build_eval_split.py)", ""]

    L += ["## Test 2 — faint (low-gain) positives: information limit or generalization?"]
    if ev and "gain" in ev:
        evb = ev["gain"]["score_by_gain"]["positive_bins"]
        trb = tr["gain"]["score_by_gain"]["positive_bins"] if (tr and "gain" in tr) else [None] * 4
        L += ["- mean model score on present positives by gain bin (**eval | train**):",
              "  | gain bin | eval | train |", "  |---|---|---|"]
        for i, b in enumerate(evb):
            L.append(f"  | [{b['gain_lo']:.3f}, {b['gain_hi']:.3f}) | {b['mean']:.3f} | "
                     f"{trb[i]['mean']:.3f} |" if trb[i] else f"  | [{b['gain_lo']:.3f}, {b['gain_hi']:.3f}) | {b['mean']:.3f} | — |")
        en = ev["gain"]["score_by_gain"]["negatives"]; tn = tr["gain"]["score_by_gain"]["negatives"] if (tr and "gain" in tr) else None
        L.append(f"  | negatives (n={en['n']}) | {en['mean']:.3f} (med {en['median']:.3f}) | "
                 + (f"{tn['mean']:.3f} (med {tn['median']:.3f}) |" if tn else "— |"))
        L += [f"- gating-AUC lift (faint dropped): eval {ev['gain']['lift']:+.4f}"
              + (f" | train {tr['gain']['lift']:+.4f}" if (tr and 'gain' in tr) else ""),
              f"- corr(gain, score): eval {ev['gain']['score_by_gain']['corr_gain_score']:+.3f}"
              + (f" | train {tr['gain']['score_by_gain']['corr_gain_score']:+.3f}" if (tr and 'gain' in tr) else "")]
        if "test2_interpretation" in R:
            L += [f"- **{R['test2_interpretation']}**"]
        L += ["", "_(Not a label to threshold — rank-based metric, faint calls are valid positives; dropping the "
              "hardest positives inflates AUC for any model.)_", ""]
    else:
        L += ["- skipped: no gains.npy (rebuild eval with build_eval_split.py)", ""]

    L += ["## Test 3 — feature ceiling?"]
    if ev:
        ep, tp = ev["perch_alone"], (tr["perch_alone"] if tr else None)
        L += ["- Perch-protohead-alone vs decoder, on the same Perch-known classes (**eval | train**):",
              f"  - Perch alone: {_col2(ep['perch_alone'], tp['perch_alone'] if tp else None)}",
              f"  - decoder:     {_col2(ep['decoder_same_classes'], tp['decoder_same_classes'] if tp else None)}",
              f"  - gap (dec−Perch): {_col2(ep['gap'], tp['gap'] if tp else None, '{:+.4f}')}",
              f"- linear probe on Perch embedding (eval): **{R.get('linear_probe_auc_eval')}** vs decoder {ev['macro_auc']:.4f}",
              f"- **{'NEAR FROZEN-FEATURE CEILING (decoder barely beats Perch head) -> headroom is the non-bird/Perch-missing tail' if ep['gap'] < 0.03 else 'decoder beats Perch head -> frozen features have exploitable structure'}**", ""]

    L += ["## Per-class decomposition (taxon macro-AUC, **eval | train**)", "| taxon | eval | train |", "|---|---|---|"]
    evt = ev["decomp"]["macro_by_taxon"] if ev else {}
    trt = tr["decomp"]["macro_by_taxon"] if tr else {}
    for k in sorted(evt):
        L.append(f"| {k} | {evt[k]:.3f} | {trt.get(k, '—') if not isinstance(trt.get(k), float) else f'{trt[k]:.3f}'} |")
    if ev:
        L += [f"- in-Perch vs not (eval): {ev['decomp']['macro_in_perch']:.4f} | {ev['decomp']['macro_not_in_perch']:.4f}",
              f"- AUC percentiles [5,25,50,75,95] (eval): {ev['decomp']['auc_pctiles']}", "",
              "### 15 worst classes (eval)", "| our_id | name | AUC | n_pos | in_perch | taxon |", "|---|---|---|---|---|---|"]
        L += [f"| {w['our_id']} | {w['name']} | {w['auc']} | {w['n_pos']} | {w['in_perch']} | {w['taxon']} |"
              for w in ev["decomp"]["worst_15"]]

    fq = R.get("frequency")
    if fq:
        r = fq["raw_train_per_class"]; e = fq["effective_train_per_class"]; v = fq["val_per_class"]
        bb = fq["eval_auc_by_effective_freq_bin"]; nb = sum(b["n_classes"] for b in bb)
        L += ["", "## Class frequency vs performance — does the model do worse on rare classes?", "",
              "*How to read this.* A class's **raw train frequency** = the number of 5-second training clips that "
              "contain it (before any augmentation). Its **effective frequency** = how many training windows actually "
              "contain it in one epoch *after* the mosaic augmentation (and any resampling) — this is **measured by "
              "simulating one epoch of the real sampling recipe**, not assumed, so it will reflect class-balanced "
              "sampling automatically if/when we add it. We take the eval-scored classes, sort them by effective "
              f"frequency, split into **{fq['n_bins']} equal groups (deciles, ~{nb // fq['n_bins']} classes each)**, and "
              "report each group's average per-class eval AUC; if AUC rises from the rarest decile to the most-frequent "
              "one, the model is systematically worse on rare classes (a 'long tail' problem).", "",
              f"- **Raw** train clips per class (no aug), over {r['n_classes']} classes: min {r['min']}, "
              f"median {r['median']}, max {r['max']}; **{r['classes_under_20']} classes have <20 clips**.",
              f"- **Effective** windows per class per epoch (after aug, simulated): min {e['min']}, median {e['median']}, "
              f"max {e['max']} — on average **{e['mean_effective_over_raw']}×** the raw count.",
              f"- **Val ({cfg.val_source})** positive windows per class: min {v['min']}, median {v['median']}, "
              f"max {v['max']} ({v['n_classes']} classes).", "",
              f"Per-class eval AUC grouped by **effective training frequency** ({nb} eval-scored classes, {fq['n_bins']} deciles):",
              "", "| group (rarest → most frequent) | effective windows/class in group | # of classes in group | avg eval AUC of these classes |",
              "|---|---|---|---|"]
        L += [f"| decile {k + 1} | {b['eff_range'][0]}–{b['eff_range'][1]} | {b['n_classes']} | {b['mean_eval_auc']:.4f} |"
              for k, b in enumerate(bb)]
        L += ["",
              f"- **corr(eval per-class AUC, log10 effective freq) = {fq['corr_evalAUC_log_effective_freq']}** "
              "— positive ⇒ rarer classes tend to score lower.",
              "- **Takeaway:** if the rarest deciles lag, **class-balanced sampling / oversampling** is the lever; "
              "this table is measured from the live recipe, so it will track that change automatically."]

    dm = R.get("domain")
    if dm:
        def g(a, b):
            return f"{a - b:+.4f}" if (a is not None and b is not None) else "—"
        sst_n = dm.get("ss_train_n"); ssv_n = dm.get("ss_val_n")
        L += ["", "## Domain disparity — real soundscape vs synthetic focal-mosaic", "",
              "Macro-AUC on **real soundscape** windows vs the **synthetic focal-mosaic** windows the model mostly "
              f"trains on, for each split. *Train* = data the model saw (`ss_train`, {sst_n} windows, in-sample); "
              f"*val* = held out (`ss_val`, {ssv_n} windows). The two domains cover different class populations, so "
              "read it **by column** (each domain's train→val drop), not just the per-row mosaic−soundscape gap.", "",
              "| split | real-soundscape AUC | focal-mosaic AUC | mosaic − soundscape |", "|---|---|---|---|",
              f"| train | {dm.get('ss_train_auc', '—')} | {dm.get('mosaic_train_auc', '—')} | {g(dm.get('mosaic_train_auc'), dm.get('ss_train_auc'))} |",
              f"| val   | {dm.get('ss_val_auc', '—')} | {dm.get('mosaic_eval_auc', '—')} | {g(dm.get('mosaic_eval_auc'), dm.get('ss_val_auc'))} |",
              ""]
        ssd = g(dm.get("ss_train_auc"), dm.get("ss_val_auc"))            # soundscape train→val drop
        mod = g(dm.get("mosaic_train_auc"), dm.get("mosaic_eval_auc"))   # mosaic train→val drop
        L += [f"- **train→val drop per domain:** soundscape {ssd}  vs  focal-mosaic {mod}.",
              f"- If the soundscape drop is much larger than the mosaic drop, the model is **overfitting the tiny "
              f"`ss_train` ({sst_n} windows)** and not transferring to held-out soundscapes — so the focal→soundscape "
              "gap on val is largely a *generalization* gap from too little labelled soundscape, not just a static "
              "domain shift. Lever: more labelled soundscape / Phase-2 self-distillation on unlabeled soundscapes.",
              "- If both drops are small and similar, it's an inherent representation gap instead."]
    path.write_text("\n".join(L) + "\n")
