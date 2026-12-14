"""
STAGE A - Reproduce the official Suh et al. (2025) Random Forest result for FRUITY.

Runs the authors' own pipeline (their data loading, their 80/20 split, their 5-fold CV,
their metric code, their RF settings) for ONE feature set (md = 8 RDKit descriptors),
ONE model (rf) and ONE label (FRUITY). Data loading and splitting below are copied from the
"# === main ===" block of the official notebook; only the restriction to md/rf/FRUITY is ours.

Published reference (official notebook output, cell 8): FRUITY, md-rf, test AUROC = 0.8317
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from official_suh2025 import prepare_md_df, run_binary_models  # official, unchanged

PUBLISHED_AUROC = 0.8317


def main(data, out):
    os.makedirs(out, exist_ok=True)
    # ---- official loading / filtering (copied) ----
    df = pd.read_csv(data)
    df = df.drop_duplicates('smiles').dropna(subset=['smiles', 'molblock'])
    df[['fragrance1', 'fragrance2', 'fragrance3']] = (
        df[['ifra1', 'ifra2', 'ifra3']]
        .rename(columns={'ifra1': 'fragrance1', 'ifra2': 'fragrance2', 'ifra3': 'fragrance3'})
        .apply(lambda x: x.str.upper()))
    all_labels = sorted(set(df['fragrance1'].dropna()).union(df['fragrance2'].dropna())
                        .union(df['fragrance3'].dropna()))
    df = df[df[['fragrance1', 'fragrance2', 'fragrance3']].apply(
        lambda r: any(lbl in all_labels for lbl in r), axis=1)].reset_index(drop=True)
    df['stratify_label'] = df.apply(lambda r: next(lbl for lbl in all_labels if lbl in r.values), axis=1)

    # ---- official md features (8 descriptors) ----
    md_x, md_y = prepare_md_df(df, all_labels)

    # ---- official split (copied) ----
    counts = df['stratify_label'].value_counts()
    valid = counts[counts >= 2].index
    n_dropped = int((~df['stratify_label'].isin(valid)).sum())
    df = df[df['stratify_label'].isin(valid)].reset_index(drop=True)
    if n_dropped:
        # md_x and md_y were both built BEFORE this filter, so they still match each other.
        # Side effect in the official code: the split indices come from the filtered frame, so the
        # last rows of md_x/md_y are never used and stratification is slightly shifted. Kept as-is
        # because we are reproducing the published pipeline exactly.
        print(f"Note: official stratify filter removed {n_dropped} rows (kept as published)")
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=df['stratify_label'], random_state=42)

    # ---- official RF settings ----
    models = {'rf': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)}
    y = md_y[['FRUITY']]
    res = run_binary_models('md', md_x.iloc[idx_tr], md_x.iloc[idx_te], y.iloc[idx_tr], y.iloc[idx_te], models)

    r = res.iloc[0].to_dict()
    summary = {
        "rows_after_official_cleaning": int(len(df)),
        "rows_dropped_by_stratify_filter": n_dropped,
        "train_rows": len(idx_tr), "test_rows": len(idx_te),
        "fruity_prevalence_test": round(float(y.iloc[idx_te]['FRUITY'].mean()), 4),
        "published_test_auroc": PUBLISHED_AUROC,
        "reproduced_test_auroc": round(float(r['auroc_test']), 4),
        "difference": round(float(r['auroc_test']) - PUBLISHED_AUROC, 4),
        "all_metrics": {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()},
    }
    json.dump(summary, open(f"{out}/stage_a_reproduction.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Dataset2_final_w_molblock.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)
