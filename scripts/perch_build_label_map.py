#!/usr/bin/env python3
"""Map our 234 species -> Perch 2.0 logit columns by scientific name.

Perch 2.0's logit head ('labels' class list) is keyed by scientific name. We
join our taxonomy.csv scientific_name (lowercased/stripped) onto it.

Run in the `perch` env (needs the model's class list).
Outputs (under experiments/perch_eval/):
  perch_label_map.csv  primary_label, scientific_name, class_name, perch_col (-1 = uncovered)
  keep_cols.npy        perch column indices for covered species (for the extractor to subset logits)
  keep_species.npy     parallel primary_label strings (column j of saved logits -> this species)
"""
import numpy as np, pandas as pd
from pathlib import Path
from perch_hoplite.zoo import model_configs

OUT = Path("experiments/perch_eval"); OUT.mkdir(parents=True, exist_ok=True)
m = model_configs.load_model_by_name("perch_v2")
perch_classes = [s.strip() for s in m.class_list["labels"].classes]
sci_to_col = {s.lower(): i for i, s in enumerate(perch_classes)}

tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str})
tax["perch_col"] = (tax.scientific_name.str.strip().str.lower()
                    .map(sci_to_col).fillna(-1).astype(int))
tax[["primary_label", "scientific_name", "class_name", "perch_col"]].to_csv(
    OUT / "perch_label_map.csv", index=False)

cov = tax[tax.perch_col >= 0]
np.save(OUT / "keep_cols.npy", cov.perch_col.values.astype(np.int64))
np.save(OUT / "keep_species.npy", cov.primary_label.values.astype(object))
print(f"Perch covers {len(cov)}/{len(tax)} of our species; wrote map + keep_cols/keep_species")
