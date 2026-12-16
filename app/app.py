import json
import os
import warnings
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "historic_rf"
REC = ROOT / "recent_xgb_morgan"
sys.path.insert(0, str(REC / "src"))
from official_suh2025 import smiles_to_descriptors, molblock_to_fingerprint, prepare_st_df

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
MAIN, ACCENT = "#818CF8", "#FBBF24"
INK, SOFT = "#FFFFFF", "#CBD5E1"
BG, PANEL, LINE = "#0B1120", "#151E32", "#26324D"
DESC = ["MolWt", "NumHDonors", "NumHAcceptors", "TPSA", "MolLogP", "NumRotatableBonds", "HeavyAtomCount", "RingCount"]
MEANING = {
    "MolWt": "how heavy the molecule is",
    "NumHDonors": "O-H and N-H groups",
    "NumHAcceptors": "O and N atoms",
    "TPSA": "how polar the surface is",
    "MolLogP": "high = oily, low = likes water",
    "NumRotatableBonds": "how flexible it is",
    "HeavyAtomCount": "atoms except hydrogen",
    "RingCount": "number of rings",
}

GUIDE = {
    "Fruity esters": {
        "Ethyl butanoate": ("pineapple", "CCCC(=O)OCC"),
        "Isoamyl acetate": ("banana", "CC(C)CCOC(C)=O"),
        "Ethyl hexanoate": ("green apple", "CCCCCC(=O)OCC"),
        "Hexyl acetate": ("pear", "CCCCCCOC(C)=O"),
        "Ethyl 2-methylbutanoate": ("apple", "CCC(C)C(=O)OCC"),
        "Methyl butanoate": ("apple", "CCCC(=O)OC"),
        "Ethyl acetate": ("sweet, nail polish", "CCOC(C)=O"),
        "Butyl acetate": ("banana, sweet", "CCCCOC(C)=O"),
        "Isobutyl acetate": ("raspberry, apple", "CC(C)COC(C)=O"),
        "Ethyl propanoate": ("fruity, rum", "CCC(=O)OCC"),
        "Pentyl butanoate": ("apricot", "CCCC(=O)OCCCCC"),
        "Octyl acetate": ("orange", "CCCCCCCCOC(C)=O"),
        "Allyl hexanoate": ("pineapple", "C=CCOC(=O)CCCCC"),
        "Benzyl acetate": ("jasmine, pear", "CC(=O)OCc1ccccc1"),
        "Methyl anthranilate": ("grape", "COC(=O)c1ccccc1N"),
    },
    "Lactones and ketones": {
        "gamma-Decalactone": ("peach", "CCCCCCC1CCC(=O)O1"),
        "gamma-Undecalactone": ("peach", "CCCCCCCC1CCC(=O)O1"),
        "delta-Decalactone": ("coconut, peach", "CCCCCC1CCCC(=O)O1"),
        "Raspberry ketone": ("raspberry", "CC(=O)CCc1ccc(O)cc1"),
        "Furaneol": ("strawberry, caramel", "CC1OC(C)=C(O)C1=O"),
        "2-Heptanone": ("banana, cheesy", "CCCCCC(C)=O"),
        "beta-Ionone": ("violet, berry", "CC(=O)/C=C/C1=C(C)CCCC1(C)C"),
    },
    "Citrus, floral and green": {
        "Limonene": ("orange peel", "CC1=CCC(CC1)C(C)=C"),
        "Citral": ("lemon", "CC(C)=CCCC(C)=CC=O"),
        "Nonanal": ("citrus, waxy", "CCCCCCCCC=O"),
        "Hexanal": ("cut grass", "CCCCCC=O"),
        "Linalool": ("floral, lavender", "CC(C)=CCCC(C)(O)C=C"),
        "Geraniol": ("rose", "CC(C)=CCCC(C)=CCO"),
    },
    "Not fruity": {
        "Vanillin": ("vanilla", "COc1cc(C=O)ccc1O"),
        "Menthol": ("mint", "CC(C)C1CCC(C)CC1O"),
        "Camphor": ("medicinal", "CC1(C)C2CCC1(C)C(=O)C2"),
        "Coumarin": ("hay", "O=c1ccc2ccccc2o1"),
        "Eugenol": ("clove", "COc1cc(CC=C)ccc1O"),
        "Cinnamaldehyde": ("cinnamon", "O=C/C=C/c1ccccc1"),
        "Benzaldehyde": ("almond", "O=Cc1ccccc1"),
        "Guaiacol": ("smoky", "COc1ccccc1O"),
        "Indole": ("animal", "c1ccc2[nH]ccc2c1"),
        "Muscone": ("musk", "CC1CCCCCCCCCCCCC(=O)C1"),
        "Dimethyl sulfide": ("cabbage", "CSC"),
        "Acetic acid": ("vinegar", "CC(=O)O"),
        "Glucose": ("odourless", "OCC1OC(O)C(O)C(O)C1O"),
    },
    "New molecules (not in the dataset)": {
        "Ethyl 4-methylhexanoate": ("unknown, ester family", "CCC(C)CCC(=O)OCC"),
        "2-Ethylhexyl butanoate": ("unknown, ester family", "CCCCC(CC)COC(=O)CCC"),
        "2-Ethylhexyl pentanoate": ("unknown, ester family", "CCCCC(=O)OCC(CC)CCCC"),
        "Cyclohexyl octanoate": ("unknown, ester family", "CCCCCCCC(=O)OC1CCCCC1"),
        "Ibuprofen": ("medicine", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
        "Lidocaine": ("medicine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
        "Atenolol": ("medicine", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    },
}

st.set_page_config(page_title="Predicting the FRUITY smell", layout="wide")
st.markdown(f"""
<style>
.stApp {{background: radial-gradient(circle at 20% 0%, #1E1B4B 0%, {BG} 45%);}}
[data-testid="stSidebar"] {{background: #0F172A; border-right: 1px solid {LINE};}}
[data-testid="stToolbar"] {{display: none;}}
header[data-testid="stHeader"] {{background: transparent;}}
.stApp, .stApp p, .stApp label, .stApp li, .stApp summary, .stApp span, [data-testid="stSidebar"] * {{color: {INK};}}
h1, h2, h3, h4 {{color: {INK} !important;}}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{color: {SOFT} !important;}}
button[kind="primary"], [data-testid="stBaseButton-primary"] {{background: linear-gradient(90deg, #6366F1, {MAIN}) !important;
        border: none !important; border-radius: 10px; padding: 0.6rem 0; box-shadow: 0 0 18px rgba(129,140,248,0.45);}}
button[kind="primary"] p {{color: white !important; font-weight: 600;}}
[data-testid="stStatusWidget"], [data-testid="stExpander"] details {{background: {PANEL}; border-color: {LINE} !important;}}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] input, [data-baseweb="popover"] li,
[data-baseweb="popover"] ul {{background: {PANEL} !important; color: {INK} !important; border-color: {LINE} !important;}}
[data-testid="stTabs"] button p {{color: {INK};}}
div[data-baseweb="select"] div, div[data-baseweb="input"] div, .stTextInput input {{background-color: {PANEL} !important; color: {INK} !important;}}
div[data-baseweb="select"] *, .stTextInput input {{color: {INK} !important; -webkit-text-fill-color: {INK} !important;}}
div[data-baseweb="select"] svg {{fill: {INK} !important;}}
div[data-baseweb="popover"] *, ul[role="listbox"], ul[role="listbox"] li {{background-color: {PANEL} !important; color: {INK} !important;}}
ul[role="listbox"] li:hover, li[aria-selected="true"] {{background-color: {LINE} !important;}}
[data-testid="stRadio"] [role="radio"] > div:first-child {{border-color: {MAIN} !important;}}
[data-testid="stSelectbox"] [role="group"], [data-testid="stSelectbox"] input, [data-testid="stTextInput"] div,
[data-testid="stTextInput"] input {{background-color: {PANEL} !important; color: {INK} !important;
        -webkit-text-fill-color: {INK} !important; border-color: {LINE} !important;}}
[data-testid="stSelectbox"] svg {{fill: {INK} !important; color: {INK} !important;}}
[role="listbox"], [role="option"] {{background-color: {PANEL} !important; color: {INK} !important;}}
[role="option"]:hover, [role="option"][aria-selected="true"] {{background-color: {LINE} !important;}}
.card {{background: {PANEL}; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; color: {INK}; height: 100%;}}
.card .label {{color: {SOFT}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;}}
.card .big {{font-size: 1.9rem; font-weight: 700; color: {MAIN};}}
.card .big.accent {{color: {ACCENT};}}
.card .big.name {{font-size: 1.3rem;}}
.card .small {{color: {SOFT}; font-size: 0.85rem;}}
.card .small b {{color: {INK};}}
.part {{display: flex; gap: 12px; padding: 9px 0; border-bottom: 1px solid {LINE}; color: {INK}; font-size: 0.92rem;}}
.part:last-child {{border-bottom: none;}}
.part .num {{flex: 0 0 26px; height: 26px; border-radius: 50%; background: {ACCENT}; color: {BG} !important;
        font-weight: 700; display: flex; align-items: center; justify-content: center;}}
.part b {{color: {ACCENT};}}
.part .nums {{color: {MAIN} !important; font-size: 0.8rem;}}
.hero {{background: linear-gradient(120deg, #312E81 0%, #4F46E5 60%, #6366F1 100%); border-radius: 18px;
        padding: 22px 26px; margin-bottom: 14px; border: 1px solid #4F46E5;}}
.hero h1 {{color: white !important; font-size: 2rem; margin: 0 0 6px 0;}}
.hero p {{color: #E0E7FF !important; margin: 0;}}
.verdict {{border-radius: 14px; padding: 18px 22px; font-size: 1.25rem; color: {INK}; margin: 8px 0 14px 0;}}
.verdict.yes {{background: rgba(251,191,36,0.12); border: 2px solid {ACCENT}; box-shadow: 0 0 22px rgba(251,191,36,0.25);}}
.verdict.no {{background: rgba(129,140,248,0.12); border: 2px solid {MAIN}; box-shadow: 0 0 22px rgba(129,140,248,0.25);}}
.verdict.mixed {{background: {PANEL}; border: 2px dashed {ACCENT};}}
.verdict b {{color: {ACCENT};}}
.verdict.no b {{color: {MAIN};}}
.verdict .small {{color: {SOFT} !important; font-size: 0.9rem; display: block; margin-top: 4px;}}
.pill {{display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 0.8rem; margin: 2px 4px 2px 0;
        background: rgba(129,140,248,0.15); color: #C7D2FE !important; border: 1px solid rgba(129,140,248,0.4);}}
.pill.accent {{background: rgba(251,191,36,0.15); color: #FDE68A !important; border-color: rgba(251,191,36,0.5);}}
</style>
""", unsafe_allow_html=True)


def canon_or_none(smi):
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToSmiles(mol) if mol else None


@st.cache_resource
def load_models():
    data = pd.read_csv(HIST / "outputs" / "partition.csv")
    rf = joblib.load(HIST / "outputs" / "historic_rf_model.joblib")

    # recent model: the authors' cleaning, split and XGBoost settings (Suh et al. 2025), FRUITY only
    df = pd.read_csv(REC / "data" / "Dataset2_final_w_molblock.csv")
    df = df.drop_duplicates('smiles').dropna(subset=['smiles', 'molblock'])
    df[['fragrance1', 'fragrance2', 'fragrance3']] = (
        df[['ifra1', 'ifra2', 'ifra3']]
        .rename(columns={'ifra1': 'fragrance1', 'ifra2': 'fragrance2', 'ifra3': 'fragrance3'})
        .apply(lambda x: x.str.upper()))
    all_labels = sorted(set(df['fragrance1'].dropna()).union(df['fragrance2'].dropna()).union(df['fragrance3'].dropna()))
    df = df[df[['fragrance1', 'fragrance2', 'fragrance3']].apply(
        lambda r: any(lbl in all_labels for lbl in r), axis=1)].reset_index(drop=True)
    df['stratify_label'] = df.apply(lambda r: next(lbl for lbl in all_labels if lbl in r.values), axis=1)
    st_x, st_y = prepare_st_df(df, {lbl: i for i, lbl in enumerate(all_labels)})
    smiles_rows = df['smiles'].values                     # rows of st_x, before the authors' filtering step
    counts = df['stratify_label'].value_counts()
    df = df[df['stratify_label'].isin(counts[counts >= 2].index)].reset_index(drop=True)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=df['stratify_label'], random_state=42)
    xgb = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb.fit(st_x.iloc[idx_tr], st_y.iloc[idx_tr]['FRUITY'].astype(int).values)
    xgb_train = {canon_or_none(s) for s in smiles_rows[idx_tr]}
    xgb_test = {canon_or_none(s) for s in smiles_rows[idx_te]}
    return data, rf, xgb, st_x.columns, xgb_train, xgb_test


def pubchem_smiles(name):
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,IsomericSMILES/JSON"
    with urllib.request.urlopen(url.format(urllib.parse.quote(name)), timeout=8) as r:
        props = json.load(r)["PropertyTable"]["Properties"][0]
    return props.get("SMILES") or props.get("IsomericSMILES")


def card(label, big, small="", accent=False, name=False):
    cls = "big" + (" accent" if accent else "") + (" name" if name else "")
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="{cls}">{big}</div><div class="small">{small}</div></div>')


def sphere(c, r, n=16):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n))
    pts = np.c_[(np.cos(u) * np.sin(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(v).ravel()] * r + c
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            k = i * n + j
            faces += [[k, k + 1, k + n], [k + 1, k + n + 1, k + n]]
    return pts, np.array(faces)


def tube(p1, p2, r, n=14):
    d = (p2 - p1) / np.linalg.norm(p2 - p1)
    a = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    ring = [np.cos(t) * a + np.sin(t) * b for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    pts = np.array([p1 + r * q for q in ring] + [p2 + r * q for q in ring])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, i + n], [j, j + n, i + n]]
    return pts, np.array(faces)


def mesh(parts, colour, name):
    pts, faces, start = [], [], 0
    for p, f in parts:
        pts.append(p)
        faces.append(f + start)
        start += len(p)
    pts, faces = np.vstack(pts), np.vstack(faces)
    return go.Mesh3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     color=colour, name=name, hoverinfo="skip", flatshading=False,
                     lighting=dict(ambient=0.35, diffuse=0.85, specular=0.7, roughness=0.25, fresnel=0.3),
                     lightposition=dict(x=100, y=200, z=300))


PARTS = [
    ("Acid group", "[CX3](=O)[OX2H1]", None, "often sour, cheesy or vinegar smells", "NumHDonors, NumHAcceptors, TPSA"),
    ("Lactone ring", "[#6][CX3;R](=O)[OX2;R][#6]", (1, 2, 3), "often creamy, peach or coconut smells", "NumHAcceptors, TPSA, RingCount"),
    ("Ester group", "[#6][CX3](=O)[OX2H0][#6]", (1, 2, 3), "the classic fruity group (banana, apple, pineapple)", "NumHAcceptors, TPSA"),
    ("Aldehyde group", "[CX3H1](=O)", None, "often sharp green, citrus or almond smells", "NumHAcceptors, TPSA"),
    ("Ketone group", "[#6][CX3](=O)[#6]", (1, 2), "can give fruity, buttery or minty smells", "NumHAcceptors, TPSA"),
    ("Amide group", "[CX3](=O)[NX3]", None, "usually weak smell, common in medicines", "NumHDonors, NumHAcceptors, TPSA"),
    ("Phenol OH", "[OX2H]c", (0,), "often smoky or medicinal smells", "NumHDonors, TPSA"),
    ("Alcohol OH", "[OX2H][#6]", (0,), "often floral or soft smells, makes it like water more", "NumHDonors, TPSA"),
    ("Amine N", "[NX3;!$(N[#6]=O)]", None, "often fishy or animal smells", "NumHDonors, NumHAcceptors"),
    ("Ether oxygen", "[OD2;!$(O[#6]=O)]([#6])[#6]", (0,), "often sweet, spicy or anise smells", "NumHAcceptors, TPSA"),
    ("Sulfur atom", "[#16]", None, "strong cabbage, garlic or onion smells", "TPSA"),
    ("C=C double bond", "[C;!a]=[C;!a]", None, "often fresh citrus or green smells", "NumRotatableBonds"),
]


def find_parts(mol):
    used, parts = set(), []
    for name, smarts, keep, note, nums in PARTS:
        for match in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            atoms = [match[i] for i in keep] if keep else list(match)
            if used & set(atoms):
                continue
            used |= set(atoms)
            parts.append(dict(name=name, atoms=atoms, note=note, nums=nums))
    lactone = {i for p in parts if p["name"] == "Lactone ring" for i in p["atoms"]}
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            parts.append(dict(name="Aromatic ring", atoms=list(ring), note="flat ring, common in sweet, spicy and floral smells",
                              nums="RingCount, MolLogP"))
        elif not lactone & set(ring):
            parts.append(dict(name="Ring", atoms=list(ring), note="a rigid loop of atoms that changes the shape",
                              nums="RingCount"))
        used |= set(ring)
    chain = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and a.GetIdx() not in used]
    if len(chain) > 1:
        parts.append(dict(name="Carbon chain", atoms=chain, note="the oily backbone: longer chains are heavier and more oily",
                          nums="MolWt, MolLogP, NumRotatableBonds, HeavyAtomCount"))
    names = list(dict.fromkeys(p["name"] for p in parts))
    for p in parts:
        p["num"] = names.index(p["name"]) + 1
    return parts


def molecule_3d(mol, parts):
    m = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(m, randomSeed=42) != 0:
        AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:
        pass
    pos = m.GetConformer().GetPositions()
    pos = pos - pos.mean(axis=0)
    sym = [a.GetSymbol() for a in m.GetAtoms()]
    groups = {"C": [], "H": [], "X": [], "bond": []}
    for i, s in enumerate(sym):
        key = s if s in ("C", "H") else "X"
        groups[key].append(sphere(pos[i], 0.22 if s == "H" else 0.36 if s == "C" else 0.40))
    for bond in m.GetBonds():
        p1, p2 = pos[bond.GetBeginAtomIdx()], pos[bond.GetEndAtomIdx()]
        order = bond.GetBondTypeAsDouble()
        if order in (2, 3):
            d = p2 - p1
            side = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 * np.linalg.norm(d) else [0, 1, 0])
            side = side / np.linalg.norm(side) * 0.13
            shifts = [-side, side] if order == 2 else [-side * 1.4, 0 * side, side * 1.4]
            for sh in shifts:
                groups["bond"].append(tube(p1 + sh, p2 + sh, 0.06))
        else:
            groups["bond"].append(tube(p1, p2, 0.1))
    colours = {"C": MAIN, "H": "#E2E8F0", "X": ACCENT, "bond": "#64748B"}
    traces = [mesh(p, colours[k], k) for k, p in groups.items() if p]
    glow = [sphere(pos[i], 0.7) for p in parts if p["name"] not in ("Carbon chain", "Ring", "Aromatic ring") for i in p["atoms"]]
    if glow:
        g = mesh(glow, ACCENT, "glow")
        g.update(opacity=0.18, lighting=dict(ambient=1, diffuse=0, specular=0))
        traces.append(g)
    lx, ly, lz, lt = [], [], [], []
    shown = set()
    anchors = []
    for p in parts:
        c = pos[p["atoms"]].mean(axis=0)
        anchors.append(pos[p["atoms"]][np.argmin(((pos[p["atoms"]] - c) ** 2).sum(axis=1))])
    angles = [np.arctan2(a[1], a[0]) for a in anchors]
    order = np.argsort(angles)
    ring_r = np.linalg.norm(pos[:, :2], axis=1).max() * 0.85 + 0.6
    top = pos[:, 2].max() + 1.0
    lx, ly, lz, lt = [], [], [], []
    for rank, k in enumerate(order):
        p, c = parts[k], anchors[k]
        t = angles[order[0]] + 2 * np.pi * rank / len(parts)
        spot = np.array([ring_r * np.cos(t), ring_r * np.sin(t), top])
        lx += [c[0], spot[0], None]
        ly += [c[1], spot[1], None]
        lz += [c[2], spot[2], None]
        lt.append((spot, f"<b>{p['num']}</b>" + ("" if p["num"] in shown else f" {p['name']}")))
        shown.add(p["num"])
    traces.append(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="rgba(255,255,255,0.6)", width=2, dash="dot"), hoverinfo="skip"))
    traces.append(go.Scatter3d(x=[t[0][0] for t in lt], y=[t[0][1] for t in lt], z=[t[0][2] for t in lt],
                               mode="markers+text", text=[t[1] for t in lt], textposition="top center",
                               textfont=dict(color="white", size=14), hoverinfo="skip",
                               marker=dict(size=5, color="white")))
    names = {"C": "Carbon", "H": "Hydrogen", "O": "Oxygen", "N": "Nitrogen", "S": "Sulfur", "Cl": "Chlorine",
             "F": "Fluorine", "Br": "Bromine", "P": "Phosphorus", "I": "Iodine"}
    callouts = []
    for el in dict.fromkeys(sym):
        idx = [i for i, e in enumerate(sym) if e == el]
        i = max(idx, key=lambda j: np.linalg.norm(pos[j]))
        colour = MAIN if el == "C" else "#E2E8F0" if el == "H" else ACCENT
        callouts.append((pos[i], f"{names.get(el, el)} ({el})", colour))
    double = [b for b in m.GetBonds() if b.GetBondTypeAsDouble() == 2]
    if double:
        b = max(double, key=lambda b: b.GetBeginAtom().GetSymbol() != "C" or b.GetEndAtom().GetSymbol() != "C")
        mid = (pos[b.GetBeginAtomIdx()] + pos[b.GetEndAtomIdx()]) / 2
        callouts.append((mid, f"Double bond ({b.GetBeginAtom().GetSymbol()}={b.GetEndAtom().GetSymbol()})", "white"))
    ang = [np.arctan2(p[1], p[0]) for p, _, _ in callouts]
    low = pos[:, 2].min() - 0.4
    for rank, k in enumerate(np.argsort(ang)):
        p, text, colour = callouts[k]
        t = ang[np.argsort(ang)[0]] + 2 * np.pi * (rank + 0.5) / len(callouts)
        tip = np.array([0.9 * ring_r * np.cos(t), 0.9 * ring_r * np.sin(t), low])
        traces.append(go.Scatter3d(x=[p[0], tip[0]], y=[p[1], tip[1]], z=[p[2], tip[2]], mode="lines+markers+text", marker=dict(size=[0, 4], color=colour),
                                   text=["", text], textposition="bottom center", hoverinfo="skip",
                                   textfont=dict(color=colour, size=12), line=dict(color=colour, width=1.5)))
    traces.append(go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers", text=sym,
                               hoverinfo="text", marker=dict(size=10, opacity=0)))
    hidden = dict(visible=False, showbackground=False)
    r = max(2.2, np.abs(pos).max() * 0.55)
    frames = [go.Frame(layout=dict(scene_camera=dict(eye=dict(x=1.85 * np.cos(t), y=1.85 * np.sin(t), z=1.0))))
              for t in np.linspace(0, 2 * np.pi, 120)[:-1]]
    fig = go.Figure(traces, frames=frames)
    fig.update_layout(showlegend=False, height=540, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", domain=dict(y=[0.1, 0.9]),
                                 camera=dict(eye=dict(x=1.85, y=0, z=1.0))))
    return fig


def spinning(fig, title, where):
    js = """
var gd = document.getElementById('mol3d'), on = true;
var btn = document.getElementById('spinbtn');
function spin() {
  if (!on) return;
  Plotly.animate(gd, null, {frame: {duration: 70, redraw: true}, transition: {duration: 0}, mode: 'immediate'})
    .then(spin).catch(function () {});
}
btn.onclick = function () { on = !on; btn.innerText = on ? 'Pause' : 'Spin'; if (on) spin(); else Plotly.animate(gd, [], {mode: 'immediate'}); };
gd.on('plotly_relayouting', function () { if (on) btn.click(); });
spin();
"""
    plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id="mol3d", post_script=js,
                       config={"displayModeBar": False})
    button = (f'<button id="spinbtn" style="position:absolute;top:8px;left:8px;z-index:10;background:{ACCENT};'
              f'color:{BG};border:none;border-radius:8px;padding:5px 14px;font:600 13px sans-serif;cursor:pointer">Pause</button>')
    head = (f'<div style="position:absolute;top:6px;right:10px;z-index:10;text-align:right;font-family:sans-serif">'
            f'<div style="color:white;font-weight:700;font-size:16px">{title}</div>'
            f'<div style="color:{ACCENT};font-size:12px">{where}</div></div>')
    return f'<div style="position:relative;background:transparent">{button}{head}{plot}</div>'


def gauge(title, score, thr):
    colour = ACCENT if score >= thr else MAIN
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number=dict(valueformat=".3f", font=dict(color=colour, size=40)),
        title=dict(text=title, font=dict(color=INK, size=16)),
        gauge=dict(axis=dict(range=[0, 1], tickcolor=SOFT, tickfont=dict(color=SOFT)),
                   bar=dict(color=colour, thickness=0.35), bgcolor=LINE, borderwidth=0,
                   threshold=dict(line=dict(color=INK, width=3), thickness=0.9, value=thr))))
    fig.update_layout(height=230, margin=dict(l=25, r=25, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def radar(pct):
    fig = go.Figure([
        go.Scatterpolar(r=[50] * 9, theta=DESC + DESC[:1], name="Typical training molecule",
                        line=dict(color=MAIN, dash="dot", width=2)),
        go.Scatterpolar(r=pct + pct[:1], theta=DESC + DESC[:1], name="This molecule", fill="toself",
                        fillcolor="rgba(251,191,36,0.25)", line=dict(color=ACCENT, width=3)),
    ])
    fig.update_layout(height=380, margin=dict(l=60, r=60, t=30, b=30), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK), legend=dict(orientation="h", y=-0.12),
                      polar=dict(bgcolor=PANEL, angularaxis=dict(gridcolor=LINE, linecolor=LINE),
                                 radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor=LINE, linecolor=LINE)))
    return fig


def run_pipeline(source, smiles, label, status):
    times = {}
    if source == "name":
        t = time.perf_counter()
        status.write("Looking up the name on PubChem...")
        try:
            smiles = pubchem_smiles(smiles)
        except Exception:
            status.update(label="Name not found, or no internet connection", state="error")
            return None
        times["Name lookup"] = time.perf_counter() - t
        label = f"{label} (SMILES from PubChem)"

    t = time.perf_counter()
    status.write("Step 1. Reading the SMILES with RDKit...")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        status.update(label="RDKit cannot read this SMILES. Check for typing mistakes.", state="error")
        return None
    if len(Chem.GetMolFrags(mol)) > 1:
        status.update(label="This is a mixture or a salt. Only single molecules are predicted.", state="error")
        return None
    canon = Chem.MolToSmiles(mol)
    times["Read and check the molecule"] = time.perf_counter() - t
    time.sleep(0.3)

    t = time.perf_counter()
    status.write("Step 2. Computing the 8 descriptors and the Morgan fingerprint with the authors' functions...")
    x = np.array(smiles_to_descriptors(canon), dtype=float).reshape(1, -1)
    fp = molblock_to_fingerprint(Chem.MolToMolBlock(mol)).reshape(1, -1)
    times["Compute descriptors and fingerprint"] = time.perf_counter() - t
    time.sleep(0.3)

    t = time.perf_counter()
    status.write("Step 3. Random Forest: 500 trees vote...")
    rf_score = rf["model"].predict_proba(x)[0, 1]
    votes = int(sum(tree.predict_proba(x)[0, 1] >= 0.5 for tree in rf["model"].estimators_))
    times["Random Forest prediction"] = time.perf_counter() - t
    time.sleep(0.3)

    t = time.perf_counter()
    status.write("Step 4. XGBoost: 100 boosted trees read the 1,024 fingerprint bits...")
    xgb_score = xgb.predict_proba(pd.DataFrame(fp, columns=fp_cols))[0, 1]
    times["XGBoost prediction"] = time.perf_counter() - t

    t = time.perf_counter()
    status.write("Step 5. Building the 3D shape...")
    parts = find_parts(mol)
    if canon in info.index:
        where = "Random Forest: " + ("learned from it" if info.loc[canon, "partition"] == "dev" else "locked test, unseen")
    else:
        where = "Random Forest: new molecule"
    where += " · XGBoost: " + ("learned from it" if canon in xgb_train else "test split, unseen" if canon in xgb_test
                               else "new molecule")
    title = label.split(" · ")[0] if " · " in label or source == "name" else rdMolDescriptors.CalcMolFormula(mol)
    fig3d = spinning(molecule_3d(mol, parts), title, where)
    times["3D shape"] = time.perf_counter() - t

    total = sum(times.values())
    status.update(label=f"Done. Processing took {total:.2f} seconds", state="complete", expanded=False)
    return dict(label=label, smiles=smiles, mol=mol, canon=canon, x=x[0], rf=rf_score, votes=votes,
                xgb=xgb_score, bits=int(fp.sum()), times=times, fig3d=fig3d, parts=parts)


with st.spinner("Loading the Random Forest and training the authors' XGBoost model..."):
    data, rf, xgb, fp_cols, xgb_train, xgb_test = load_models()
thr_xgb = 0.5                                              # authors' default cut-off
info = data.set_index("canon")
dev = data[data["partition"] == "dev"]
dev_x = dev[DESC].values
ap_rf = pd.read_csv(HIST / "outputs" / "test_metrics.csv").set_index("Model").loc["Random Forest (proposal)", "AP"]
rec_out = REC / "outputs" / "recent_reproduction.json"
ap_xgb = json.load(open(rec_out))["test_auprc"] if rec_out.exists() else None

st.markdown("""<div class="hero"><h1>Computational Olfaction: Predicting the FRUITY Smell</h1>
<p>Historic Random Forest (Breiman, 2001) on 8 molecular descriptors against recent XGBoost on Morgan fingerprints
(Suh, Hong and Park, 2025). Same odour dataset (Suh, Hong and Park, 2025).</p></div>""", unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
k1.markdown(card("Molecules", f"{len(data):,}", f"{int(data['FRUITY'].sum()):,} described as FRUITY"), unsafe_allow_html=True)
k2.markdown(card("Locked test set", f"{(data['partition'] == 'test').sum():,}", "Random Forest, never used for training"),
            unsafe_allow_html=True)
k3.markdown(card("Random Forest test AP", f"{ap_rf:.3f}", "historic, 2001 · grouped test set"), unsafe_allow_html=True)
k4.markdown(card("XGBoost test AP", f"{ap_xgb:.3f}" if ap_xgb else "-", "recent, 2025 · authors' test split", accent=True),
            unsafe_allow_html=True)
st.write("")

st.sidebar.markdown("### Choose a molecule")
mode = st.sidebar.radio("Molecule source", ["Molecule guide", "Locked test set", "Search by name", "Paste a SMILES"])
source, value, label = "smiles", None, ""
if mode == "Molecule guide":
    group = st.sidebar.selectbox("Group", list(GUIDE))
    choice = st.sidebar.selectbox("Molecule", [f"{n} ({v[0]})" for n, v in GUIDE[group].items()])
    name = choice.rsplit(" (", 1)[0]
    value, label = GUIDE[group][name][1], f"{name} · known smell: {GUIDE[group][name][0]}"
elif mode == "Locked test set":
    test = data[data["partition"] == "test"].reset_index(drop=True)
    only = st.sidebar.radio("Show", ["All", "FRUITY", "Not FRUITY"], horizontal=True)
    if only == "FRUITY":
        test = test[test["FRUITY"] == 1]
    elif only == "Not FRUITY":
        test = test[test["FRUITY"] == 0]
    options = [f"{r.canon}   ({r.labels.replace('|', ', ').lower()})" for r in test.itertuples()]
    if st.session_state.get("pick", 0) >= len(options):
        st.session_state.pick = 0
    if st.sidebar.button("Pick a random one"):
        st.session_state.pick = int(np.random.randint(len(options)))
    choice = st.sidebar.selectbox(f"Molecule ({len(options)}, type to search)", options,
                                  index=st.session_state.get("pick", 0))
    value, label = choice.split("   ")[0], "Molecule from the locked test set"
elif mode == "Search by name":
    value = st.sidebar.text_input("Molecule name", "ethyl butyrate").strip()
    st.sidebar.caption("Any common name, e.g. isoamyl acetate or octyl butyrate. Needs internet (PubChem).")
    source, label = "name", value
else:
    value = st.sidebar.text_input("SMILES", "CCCCC(=O)OCC").strip()
    st.sidebar.caption("Copy one from the Molecule guide tab or from pubchem.ncbi.nlm.nih.gov.")
    label = "Typed SMILES"
run = st.sidebar.button("Run prediction", type="primary", width="stretch")

tab_pred, tab_guide, tab_about = st.tabs(["Prediction", "Molecule guide", "About"])

with tab_pred:
    if run:
        with st.status("Running the pipeline...", expanded=True) as status:
            result = run_pipeline(source, value, label, status)
        st.session_state.result = result
    res = st.session_state.get("result")
    if res is None:
        st.markdown(card("Ready", "Choose a molecule, then press Run prediction",
                         "Use the panel on the left. The Molecule guide tab lists molecules you can try."),
                    unsafe_allow_html=True)
    else:
        canon, x = res["canon"], res["x"]
        truth = int(info.loc[canon, "FRUITY"]) if canon in info.index else None
        d_rf, d_xgb = int(res["rf"] >= rf["threshold"]), int(res["xgb"] >= thr_xgb)

        if d_rf == d_xgb == 1:
            box, msg = "yes", "Both models say <b>FRUITY</b>"
        elif d_rf == d_xgb == 0:
            box, msg = "no", "Both models say <b>not FRUITY</b>"
        else:
            box, msg = "mixed", f"The models disagree: only <b>{'XGBoost' if d_xgb else 'the Random Forest'}</b> says FRUITY"
        if truth is None:
            note = "New molecule: there is no recorded smell to compare with."
        else:
            note = (f"Recorded in the dataset as <b>{'FRUITY' if truth else 'not FRUITY'}</b> "
                    f"(odour words: {info.loc[canon, 'labels'].replace('|', ', ').lower()}). "
                    f"Random Forest {'correct' if d_rf == truth else 'wrong'}, "
                    f"XGBoost {'correct' if d_xgb == truth else 'wrong'}.")
        st.markdown(f'<div class="verdict {box}">{msg}<span class="small">{note}</span></div>', unsafe_allow_html=True)

        name, _, extra = res["label"].partition(" · ")
        d1, d2 = st.columns(2)
        d1.markdown(card("Input", name, f"{extra}<br>SMILES: {canon}" if extra else f"SMILES: {canon}", name=True),
                    unsafe_allow_html=True)
        d2.markdown(card("Formula", rdMolDescriptors.CalcMolFormula(res["mol"]),
                         f"{res['mol'].GetNumHeavyAtoms()} heavy atoms · single molecule"), unsafe_allow_html=True)
        st.write("")

        left, right = st.columns([1.3, 1])
        with left:
            st.markdown("#### The molecule in 3D")
            components.html(res["fig3d"], height=550)
        with right:
            st.markdown("#### What each part is")
            rows = ""
            for name in dict.fromkeys(p["name"] for p in res["parts"]):
                same = [p for p in res["parts"] if p["name"] == name]
                count = f" ×{len(same)}" if len(same) > 1 else ""
                rows += (f'<div class="part"><span class="num">{same[0]["num"]}</span><div><b>{name}{count}</b> '
                         f'<br>{same[0]["note"]}<br><span class="nums">Shows up in: {same[0]["nums"]}</span></div></div>')
            st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)
            st.caption("General chemistry patterns, not rules. The Random Forest sees these parts only through "
                       "the 8 numbers they change; XGBoost sees them as fingerprint bits.")

        st.markdown("#### The two models")
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(gauge("Random Forest (2001)", res["rf"], rf["threshold"]), width="stretch",
                            config={"displayModeBar": False})
            st.markdown(card("How it decided", f"{res['votes']} of 500 trees",
                             f"voted FRUITY. Threshold {rf['threshold']:.3f} → "
                             f"<b>{'FRUITY' if d_rf else 'not FRUITY'}</b>", accent=bool(d_rf)), unsafe_allow_html=True)
        with g2:
            st.plotly_chart(gauge("XGBoost + Morgan (2025)", res["xgb"], thr_xgb), width="stretch",
                            config={"displayModeBar": False})
            st.markdown(card("How it decided", f"{res['bits']} of 1,024 bits",
                             f"switched on, read by 100 boosted trees. Threshold {thr_xgb:.3f} → "
                             f"<b>{'FRUITY' if d_xgb else 'not FRUITY'}</b>", accent=bool(d_xgb)), unsafe_allow_html=True)

        st.markdown("#### The 8 numbers the Random Forest sees")
        pct = [float((dev_x[:, i] < x[i]).mean() * 100) for i in range(len(DESC))]
        r1, r2 = st.columns([1, 1])
        r1.plotly_chart(radar(pct), width="stretch", config={"displayModeBar": False})
        r2.dataframe(pd.DataFrame({"Descriptor": DESC, "Value": np.round(x, 2), "Meaning": [MEANING[d] for d in DESC]}),
                     hide_index=True, width="stretch", height=36 * 9 + 2)
        outside = [d for i, d in enumerate(DESC) if x[i] < rf["desc_min"][i] or x[i] > rf["desc_max"][i]]
        if outside:
            st.warning(f"Outside the range of the training data: {', '.join(outside)}. Treat this prediction with care.")


with tab_guide:
    st.markdown("#### Molecule guide")
    st.write("Choose any of these in the left panel (Molecule source → Molecule guide), "
             "or copy a SMILES into Paste a SMILES. 'In dataset' shows whether the Random Forest has seen it.")
    for group, mols in GUIDE.items():
        rows = []
        for name, (smell, smiles) in mols.items():
            c = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
            if c in info.index:
                where = "test set" if info.loc[c, "partition"] == "test" else "development data"
                lab = "FRUITY" if info.loc[c, "FRUITY"] == 1 else "not FRUITY"
            else:
                where, lab = "new", "-"
            rows.append([name, smell, smiles, where, lab])
        st.markdown(f"**{group}**")
        st.dataframe(pd.DataFrame(rows, columns=["Molecule", "Known smell", "SMILES", "In dataset", "Recorded label"]),
                     hide_index=True, width="stretch", height=36 * (len(rows) + 1) + 2)

with tab_about:
    st.markdown("""
**Pipeline:** SMILES text → RDKit check → 8 descriptors and a Morgan fingerprint (authors' functions) → Random Forest and XGBoost → FRUITY score → threshold → decision.

**Label:** FRUITY = 1 when one of the recorded odour words is exactly FRUITY.

**Data:** Random Forest: 8,182 single molecules, 2,214 FRUITY, grouped split of 6,517 development and 1,665 locked test molecules. XGBoost: the authors' own cleaning and 80:20 split (6,944 training and 1,737 test molecules).

**Historic model:** Random Forest, scikit-learn, 500 trees, balanced class weights, seed 42. Checked against Breiman and Cutler's original code in R.

**Recent model:** XGBoost on 1,024-bit Morgan fingerprints (radius 2), the best model in Suh, Hong and Park (2025), run with the authors' code and settings (100 trees, seed 42), no tuning.

**Thresholds:** Random Forest: chosen from out-of-fold development scores only. XGBoost: the authors' default of 0.5.

**Sources**
- Dataset and original code: https://osf.io/vfru6/
- scikit-learn: https://github.com/scikit-learn/scikit-learn
- Breiman and Cutler original code: https://CRAN.R-project.org/package=randomForest
- Recent method paper: https://doi.org/10.1038/s42004-025-01651-7
- XGBoost: https://github.com/dmlc/xgboost
- RDKit: https://github.com/rdkit/rdkit
- Name search: https://pubchem.ncbi.nlm.nih.gov
""")
