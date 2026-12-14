"""
Shared data preparation + partitioning (proposal Section 4.1 and 4.2).
Used by the historic Random Forest now and by TabICLv2 later, so both see the
same molecules, the same 8 descriptors and the same locked test fold.

Descriptors come from the OFFICIAL Suh et al. (2025) function smiles_to_descriptors.
"""
import hashlib, os, re, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from official_suh2025 import smiles_to_descriptors  # official, unchanged

RDLogger.DisableLog("rdApp.*")
SEED = 42
DESC = ["MolWt", "NumHDonors", "NumHAcceptors", "TPSA", "MolLogP",
        "NumRotatableBonds", "HeavyAtomCount", "RingCount"]   # same order as the official function
LABEL_COLS = ["ifra1", "ifra2", "ifra3"]
FRUIT_WORDS = r"fruit|berr|apple|pear|banana|peach|plum|cherry|pineapple|grape|melon|apricot|citrus|lemon|orange|lime"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def prepare(path):
    """Returns (table, log). table has one row per unique molecule with 8 descriptors and labels."""
    log = {"file": os.path.basename(path), "sha256": sha256(path)}
    df = pd.read_csv(path, usecols=["smiles", "cid"] + LABEL_COLS)
    log["rows_downloaded"] = len(df)

    df["mol"] = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df.smiles]
    log["excluded_parse_failure"] = int(df.mol.isna().sum())
    df = df[df.mol.notna()].copy()

    multi = df.mol.apply(lambda m: len(Chem.GetMolFrags(m)) > 1)
    log["excluded_multi_component"] = int(multi.sum())
    df = df[~multi].copy()

    tok = df[LABEL_COLS].apply(lambda c: c.astype("string").str.strip().str.upper())
    usable = tok.notna().any(axis=1)
    log["excluded_no_usable_description"] = int((~usable).sum())
    df, tok = df[usable].copy(), tok[usable]

    df["labels"] = tok.apply(lambda r: "|".join(sorted({v for v in r if isinstance(v, str)})), axis=1)
    df["canon"] = df.mol.apply(Chem.MolToSmiles)
    df["group"] = df.mol.apply(lambda m: Chem.MolToSmiles(m, isomericSmiles=False))

    # pool repeated canonical identities: union of their labels
    before = len(df)
    df = (df.groupby("canon", as_index=False)
            .agg(cid=("cid", "first"), group=("group", "first"),
                 labels=("labels", lambda s: "|".join(sorted(set("|".join(s).split("|")))))))
    log["pooled_repeated_identities"] = before - len(df)

    lab = df["labels"].str.split("|")
    df["FRUITY"] = lab.apply(lambda L: int("FRUITY" in L))              # exact whole token
    df["odorless"] = lab.apply(lambda L: "ODORLESS" in L)
    df["fruit_related_other"] = lab.apply(
        lambda L: any(re.search(FRUIT_WORDS, t, re.I) for t in L if t != "FRUITY"))

    X = np.array([smiles_to_descriptors(s) for s in df.canon], dtype=float)  # official descriptors
    df[DESC] = X
    log["descriptor_missing_values"] = int(np.isnan(X).sum())

    def scaffold(smi):
        try:
            return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False) or "ACYCLIC"
        except Exception:
            return "ERROR"
    df["scaffold"] = df.canon.apply(scaffold)
    # acyclic molecules have no ring scaffold: give each its own connectivity group so they
    # do not collapse into one giant "ACYCLIC" group in the scaffold-separated split
    df["scaffold_group"] = np.where(df.scaffold.isin(["ACYCLIC", "ERROR"]), "ACYC:" + df.group, df.scaffold)
    df["shares_desc_vector"] = df[DESC].round(4).duplicated(keep=False)

    log.update(final_molecules=len(df), fruity_positive=int(df.FRUITY.sum()),
               fruity_negative=int((df.FRUITY == 0).sum()),
               prevalence=round(float(df.FRUITY.mean()), 4),
               connectivity_groups=int(df.group.nunique()),
               molecules_sharing_descriptor_vector=int(df.shares_desc_vector.sum()))
    return df.reset_index(drop=True), log


def make_partition(df, test_fold=0, group_col="group"):
    """5-fold StratifiedGroupKFold (seed 42); fold `test_fold` = locked test; rest = development.
    Also assigns inner grouped folds inside development (for OOF thresholds)."""
    y, g = df.FRUITY.values, df[group_col].values
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, g))
    part = pd.Series("dev", index=df.index)
    part.iloc[outer[test_fold][1]] = "test"
    dev_idx = np.where(part == "dev")[0]
    inner_fold = np.full(len(df), -1)
    for k, (_, va) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                                .split(dev_idx, y[dev_idx], g[dev_idx])):
        inner_fold[dev_idx[va]] = k
    assert not set(g[part == "dev"]) & set(g[part == "test"]), "group leakage between dev and test"
    return part.values, inner_fold


def save_partition(df, part, inner_fold, path):
    out = df[["canon", "cid", "group", "scaffold", "scaffold_group", "labels", "FRUITY"] + DESC].copy()
    out["partition"], out["inner_fold"] = part, inner_fold
    out.to_csv(path, index=False)
