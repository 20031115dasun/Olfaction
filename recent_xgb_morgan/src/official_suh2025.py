"""
OFFICIAL CODE - copied WITHOUT CHANGES from:
  Suh, J., Hong, Y. and Park, C. (2025) 'A comparative study of machine learning models on
  molecular fingerprints for odor decoding', Communications Chemistry, 8, 278.
  Public OSF archive (project vfru6), file:
  src/A comparative study of machine learning models on molecular fingerprints for odor decoding_code.ipynb
  (notebook cell 3, everything above "# === main ===").

Only the import block below was added so the cell can be imported as a module.
The 'md' feature set (smiles_to_descriptors / prepare_md_df) is the 8-descriptor input of the
historic Random Forest. The 'st' feature set (molblock_to_fingerprint / prepare_st_df) gives the
1024-bit Morgan fingerprints used by the recent method, the authors' XGBoost model.
"""
import copy
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, AllChem
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                             confusion_matrix, precision_score, recall_score)
RDLogger.DisableLog("rdApp.*")

# ======================= verbatim official code starts here =======================
# --- functional groups smarts patterns ---
functional_groups = {
    'hydroxyl': Chem.MolFromSmarts('[OH]'),
    'acetate': Chem.MolFromSmarts('C(=O)[O]C'),
    'carbonyl': Chem.MolFromSmarts('[CX3]=[OX1]'),
    'carboxyl': Chem.MolFromSmarts('C(=O)O'),
    'amine': Chem.MolFromSmarts('[NX3;H2,H1;!$(NC=O)]'),
    'amide': Chem.MolFromSmarts('C(=O)N'),
    'nitrile': Chem.MolFromSmarts('C#N'),
    'ether': Chem.MolFromSmarts('[OD2]([#6])[#6]'),
    'phenol': Chem.MolFromSmarts('c1ccc(O)cc1'),
    'ester': Chem.MolFromSmarts('C(=O)OC'),
    'ketone': Chem.MolFromSmarts('C(=O)C'),
    'aldehyde': Chem.MolFromSmarts('[CX3H1](=O)[#6]'),
    'alcohol': Chem.MolFromSmarts('[CX4][OH]'),
    'thiol': Chem.MolFromSmarts('[SH]'),
    'disulfide': Chem.MolFromSmarts('[S][S]'),
    'sulfide': Chem.MolFromSmarts('[SX2]'),
    'sulfoxide': Chem.MolFromSmarts('[SX3](=O)'),
    'sulfonamide': Chem.MolFromSmarts('S(=O)(=O)N'),
    'sulfonate': Chem.MolFromSmarts('S(=O)(=O)[O-]'),
    'halide': Chem.MolFromSmarts('[F,Cl,Br,I]')
}
# --- feature extraction functions ---
def functional_groups_to_vector(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return [1 if mol and mol.HasSubstructMatch(pattern) else 0
            for pattern in functional_groups.values()]

def smiles_to_descriptors(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [np.nan] * 8
    return [
        Descriptors.MolWt(mol), Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol), Descriptors.TPSA(mol),
        Descriptors.MolLogP(mol), Descriptors.NumRotatableBonds(mol),
        Descriptors.HeavyAtomCount(mol), Descriptors.RingCount(mol)
    ]

def molblock_to_fingerprint(molblock, radius=2, nbits=1024):
    mol = Chem.MolFromMolBlock(molblock)
    if mol is None:
        return np.zeros((nbits,), dtype=int)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nbits)
    arr = np.zeros((nbits,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

# --- data preparation functions ---
def prepare_fg_df(df, target_labels):
    y = df[['fragrance1','fragrance2','fragrance3']].apply(
        lambda row: [lbl in row.values for lbl in target_labels], axis=1, result_type='expand')
    y.columns = target_labels
    x = df['smiles'].apply(lambda x: functional_groups_to_vector(x)).tolist()
    x_df = pd.DataFrame(x, columns=list(functional_groups.keys()))
    return x_df, y

def prepare_md_df(df, target_labels):
    y = df[['fragrance1','fragrance2','fragrance3']].apply(
        lambda row: [lbl in row.values for lbl in target_labels], axis=1, result_type='expand')
    y.columns = target_labels
    x = df['smiles'].apply(smiles_to_descriptors).tolist()
    cols = ['molwt','numhdonors','numhacceptors','tpsa','mollogp',
            'numrotatablebonds','heavyatomcount','ringcount']
    x_df = pd.DataFrame(x, columns=cols)
    return x_df, y

def prepare_st_df(df, label_map):
    fps = df['molblock'].apply(
        lambda mb: molblock_to_fingerprint(mb) if isinstance(mb, str) else np.zeros(1024, int))
    x = np.stack(fps.values)
    x_df = pd.DataFrame(x, columns=[f'fp_{i}' for i in range(x.shape[1])])
    y = df[['fragrance1','fragrance2','fragrance3']].apply(
        lambda row: [lbl in row.values for lbl in label_map.keys()], axis=1, result_type='expand')
    y.columns = label_map.keys()
    return x_df, y

# --- evaluation helpers ---
def safe_predict_proba(model, x, y_true, y_pred):
    proba = model.predict_proba(x)
    if proba.shape[1] == 2:
        return proba[:,1]
    fill = 1 if np.all(y_true==1) else 0
    return np.full(y_pred.shape, fill)

def get_metrics(y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba)
        auprc = average_precision_score(y_true, y_proba)
    except ValueError:
        auc = auprc = np.nan
    tn, fp, fn, tp = (confusion_matrix(y_true, y_pred).ravel() if len(np.unique(y_true))>1 else (np.nan,)*4)
    spec = tn/(tn+fp) if (tn+fp)>0 else np.nan
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    return acc, auc, auprc, spec, prec, rec

# --- unified runner ---
def run_binary_models(feature_group,x_tr, x_te, y_tr, y_te, models):
    rows = []
    for m_name, proto in models.items():
        for label in y_tr.columns:
            yb_tr = y_tr[label].values; yb_te = y_te[label].values
            pos, neg = yb_tr.sum(), len(yb_tr)-yb_tr.sum()
            entry = {'feature_group': feature_group, 'model': m_name, 'label': label}
            if pos < 2 or neg < 2:
                for metric in ['accuracy','auroc','auprc','specificity','precision','recall']:
                    entry[f'{metric}_cv'] = entry[f'{metric}_test'] = np.nan
            else:
                skf = StratifiedKFold(n_splits=min(5,pos,neg), shuffle=True, random_state=42)
                met_collect = {k:[] for k in ['accuracy','auroc','auprc','specificity','precision','recall']}
                for tr_idx, te_idx in skf.split(x_tr, yb_tr):
                    m = copy.deepcopy(proto)
                    m.fit(x_tr.iloc[tr_idx], yb_tr[tr_idx])
                    p = m.predict(x_tr.iloc[te_idx])
                    pr = safe_predict_proba(m, x_tr.iloc[te_idx], yb_tr[te_idx], p)
                    vals = get_metrics(yb_tr[te_idx], p, pr)
                    for k,v in zip(met_collect.keys(), vals): met_collect[k].append(v)
                for k in met_collect: entry[f'{k}_cv'] = np.nanmean(met_collect[k])
                m_full = copy.deepcopy(proto); m_full.fit(x_tr, yb_tr)
                p_test = m_full.predict(x_te)
                pr_test = safe_predict_proba(m_full, x_te, yb_te, p_test)
                vals_t = get_metrics(yb_te, p_test, pr_test)
                for k,v in zip(met_collect.keys(), vals_t): entry[f'{k}_test'] = v
            rows.append(entry)
    return pd.DataFrame(rows)

