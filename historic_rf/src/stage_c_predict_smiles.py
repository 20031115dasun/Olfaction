"""
STAGE C - End-to-end demo: SMILES -> validation -> 8 official descriptors -> RF FRUITY score.

  python src/stage_c_predict_smiles.py "CCCC(=O)OCC"            # one molecule
  python src/stage_c_predict_smiles.py --demo                    # built-in examples
  python src/stage_c_predict_smiles.py --file my_molecules.csv   # column 'smiles'

The score means "how strongly this resembles molecules whose catalogue description
records the exact term FRUITY". It is not a guarantee that people will smell fruit.
"""
import argparse, os, sys
import joblib, numpy as np, pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(__file__))
from official_suh2025 import smiles_to_descriptors  # official, unchanged
RDLogger.DisableLog("rdApp.*")

DEMO = {  # common fragrance / flavour molecules
    "Ethyl butanoate": "CCCC(=O)OCC",
    "Isoamyl acetate": "CC(C)CCOC(C)=O",
    "gamma-Decalactone": "CCCCCCC1CCC(=O)O1",
    "Linalool": "CC(C)=CCCC(C)(O)C=C",
    "Limonene": "CC1=CCC(CC1)C(C)=C",
    "Vanillin": "COc1cc(C=O)ccc1O",
    "Indole": "c1ccc2[nH]ccc2c1",
    "Muscone": "CC1CCCCCCCCCCCCC(=O)C1",
    "Glucose (control)": "OCC1OC(O)C(O)C(O)C1O",
}


def predict(smiles_list, bundle, names=None):
    rows = []
    for i, smi in enumerate(smiles_list):
        name = names[i] if names else ""
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            rows.append({"name": name, "smiles": smi, "status": "INVALID SMILES"}); continue
        if len(Chem.GetMolFrags(mol)) > 1:
            rows.append({"name": name, "smiles": smi, "status": "REJECTED: multi-component"}); continue
        canon = Chem.MolToSmiles(mol)
        x = np.array(smiles_to_descriptors(canon), dtype=float).reshape(1, -1)
        score = float(bundle["model"].predict_proba(x)[0, 1])
        outside = [d for d, v, lo, hi in zip(bundle["descriptors"], x[0], bundle["desc_min"], bundle["desc_max"])
                   if v < lo or v > hi]
        seen = ("in TRAINING data" if canon in bundle["train_canon"]
                else "in locked TEST data" if canon in bundle["test_canon"] else "new molecule")
        rows.append({"name": name, "smiles": canon, "status": "ok",
                     **{d: round(v, 2) for d, v in zip(bundle["descriptors"], x[0])},
                     "FRUITY score": round(score, 3),
                     "prediction": "FRUITY" if score >= bundle["threshold"] else "not FRUITY",
                     "dataset status": seen,
                     "warning": ("descriptor outside training range: " + ", ".join(outside)) if outside else ""})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("smiles", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--model", default="outputs/historic_rf_model.joblib")
    a = ap.parse_args()
    bundle = joblib.load(a.model)
    if a.demo:
        smi, names = list(DEMO.values()), list(DEMO.keys())
    elif a.file:
        t = pd.read_csv(a.file); smi, names = t.smiles.tolist(), t.get("name", pd.Series([""] * len(t))).tolist()
    else:
        smi, names = a.smiles, None
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    out = predict(smi, bundle, names)
    print(f"Decision threshold (chosen on development data): {bundle['threshold']:.3f}")
    print(out[[c for c in ["name", "smiles", "status", "FRUITY score", "prediction", "dataset status", "warning"]
               if c in out]].to_string(index=False))
