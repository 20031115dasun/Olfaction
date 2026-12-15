import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "historic_rf"
REC = ROOT / "recent_tabicl"
sys.path.insert(0, str(REC / "src"))
from official_suh2025 import smiles_to_descriptors

RDLogger.DisableLog("rdApp.*")
DESC = ["MolWt", "NumHDonors", "NumHAcceptors", "TPSA", "MolLogP", "NumRotatableBonds", "HeavyAtomCount", "RingCount"]

KNOWN = {
    "Ethyl butanoate (pineapple)": "CCCC(=O)OCC",
    "Isoamyl acetate (banana)": "CC(C)CCOC(C)=O",
    "Ethyl hexanoate (apple)": "CCCCCC(=O)OCC",
    "Hexyl acetate (pear)": "CCCCCCOC(C)=O",
    "Ethyl 2-methylbutanoate (apple)": "CCOC(=O)C(C)CC",
    "gamma-Decalactone (peach)": "CCCCCCC1CCC(=O)O1",
    "gamma-Undecalactone (peach)": "CCCCCCCC1CCC(=O)O1",
    "Raspberry ketone (raspberry)": "CC(=O)CCc1ccc(O)cc1",
    "Benzyl acetate (jasmine)": "CC(=O)OCc1ccccc1",
    "Methyl anthranilate (grape)": "COC(=O)c1ccccc1N",
    "Limonene (citrus)": "CC1=CCC(CC1)C(C)=C",
    "Linalool (floral)": "CC(C)=CCCC(C)(O)C=C",
    "Geraniol (rose)": "CC(C)=CCCC(C)=CCO",
    "Vanillin (vanilla)": "COc1cc(C=O)ccc1O",
    "Menthol (mint)": "CC(C)C1CCC(C)CC1O",
    "Coumarin (hay)": "O=c1ccc2ccccc2o1",
    "Eugenol (clove)": "COc1cc(CC=C)ccc1O",
    "Cinnamaldehyde (cinnamon)": "O=CC=Cc1ccccc1",
    "Benzaldehyde (almond)": "O=Cc1ccccc1",
    "Indole (animal)": "c1ccc2[nH]ccc2c1",
    "Muscone (musk)": "CC1CCCCCCCCCCCCC(=O)C1",
    "Glucose (odourless)": "OCC1OC(O)C(O)C(O)C1O",
}


@st.cache_resource
def load_models():
    from tabicl import TabICLClassifier
    data = pd.read_csv(REC / "inputs" / "partition.csv")
    dev = data[data["partition"] == "dev"]
    rf = joblib.load(REC / "inputs" / "historic_rf_model.joblib")
    thr_v2 = json.load(open(REC / "outputs" / "manifest_recent.json"))["thresholds"]["TabICLv2 (n_estimators=1)"]
    tabicl = TabICLClassifier(n_estimators=1, random_state=42, kv_cache=True)
    tabicl.fit(dev[DESC].values, dev["FRUITY"].values)
    return data, rf, tabicl, thr_v2


def predict(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "This is not a valid SMILES string."
    if len(Chem.GetMolFrags(mol)) > 1:
        return None, "This is a mixture or salt. Only single molecules are predicted."
    canon = Chem.MolToSmiles(mol)
    x = np.array(smiles_to_descriptors(canon)).reshape(1, -1)
    return {"mol": mol, "canon": canon, "x": x[0],
            "rf": rf["model"].predict_proba(x)[0, 1],
            "v2": tabicl.predict_proba(x)[0, 1]}, None


def score_chart(rf_score, v2_score):
    names = ["Random Forest (2001)", "TabICLv2 (2026)"]
    vals, thrs = [rf_score, v2_score], [rf["threshold"], thr_v2]
    fig, ax = plt.subplots(figsize=(6, 2.4))
    colors = ["#2ca02c" if v >= t else "#d62728" for v, t in zip(vals, thrs)]
    ax.barh(names, vals, color=colors)
    for i, (v, t) in enumerate(zip(vals, thrs)):
        ax.plot([t, t], [i - 0.4, i + 0.4], "k--")
    ax.set_xlim(0, 1)
    ax.set_xlabel("FRUITY score (dashed line = decision threshold)")
    plt.tight_layout()
    return fig


st.set_page_config(page_title="Predicting the FRUITY smell", layout="wide")
st.title("Computational Olfaction: Predicting the FRUITY Smell")
st.write("Historic Random Forest (Breiman, 2001) and recent TabICLv2 (Qu et al., 2026), "
         "both using the same 8 molecular descriptors and the same data (Suh, Hong and Park, 2025).")

with st.spinner("Loading the Random Forest and giving TabICLv2 its 6,517 context molecules..."):
    data, rf, tabicl, thr_v2 = load_models()
info = data.set_index("canon")

tab_demo, tab_results, tab_about = st.tabs(["Live prediction", "Results", "About"])

with tab_demo:
    st.sidebar.header("Choose a molecule")
    mode = st.sidebar.radio("Source", ["Well-known molecules", "Locked test set", "Type your own"])
    if mode == "Well-known molecules":
        name = st.sidebar.selectbox("Molecule", list(KNOWN))
        smiles = KNOWN[name]
    elif mode == "Locked test set":
        test = data[data["partition"] == "test"].reset_index(drop=True)
        only = st.sidebar.radio("Show", ["All", "FRUITY only", "Not FRUITY only"], horizontal=True)
        if only == "FRUITY only":
            test = test[test["FRUITY"] == 1]
        elif only == "Not FRUITY only":
            test = test[test["FRUITY"] == 0]
        options = [f"{r.canon}   ({r.labels.replace('|', ', ').lower()})" for r in test.itertuples()]
        if "pick" not in st.session_state or st.session_state.pick >= len(options):
            st.session_state.pick = 0
        if st.sidebar.button("Random test molecule"):
            st.session_state.pick = int(np.random.randint(len(options)))
        choice = st.sidebar.selectbox("Molecule (type to search)", options, index=st.session_state.pick)
        smiles = choice.split("   ")[0]
    else:
        smiles = st.sidebar.text_input("SMILES", "CCCCC(=O)OCC")

    result, error = predict(smiles)
    if error:
        st.error(error)
    else:
        canon = result["canon"]
        if canon in info.index:
            row = info.loc[canon]
            where = "development data (the models learned from it)" if row["partition"] == "dev" else "locked test set (never seen by either model)"
            truth = "FRUITY" if row["FRUITY"] == 1 else "not FRUITY"
            st.info(f"In the dataset: {where}. Recorded odour: {row['labels'].replace('|', ', ').lower()} → **{truth}**")
        else:
            st.info("New molecule: not in the dataset.")

        c1, c2, c3 = st.columns([1, 1, 1.4])
        with c1:
            st.subheader("1. Molecule")
            st.image(Draw.MolToImage(result["mol"], size=(350, 350)))
            st.caption(canon)
        with c2:
            st.subheader("2. Eight descriptors")
            st.dataframe(pd.DataFrame({"Descriptor": DESC, "Value": np.round(result["x"], 2)}),
                         hide_index=True, width="stretch")
            st.caption("Computed with the authors' original function (Suh et al., 2025).")
        with c3:
            st.subheader("3. Predictions")
            st.pyplot(score_chart(result["rf"], result["v2"]))
            truth_value = int(info.loc[canon, "FRUITY"]) if canon in info.index else None
            a, b = st.columns(2)
            for col, name, score, thr in [(a, "Random Forest", result["rf"], rf["threshold"]), (b, "TabICLv2", result["v2"], thr_v2)]:
                decision = int(score >= thr)
                text = "FRUITY" if decision else "not FRUITY"
                if truth_value is not None:
                    text += " - correct" if decision == truth_value else " - wrong"
                col.metric(name, f"{score:.3f}", text, delta_color="normal" if decision else "inverse")

with tab_results:
    st.subheader("Main results on the locked test set (1,665 molecules)")
    main = pd.read_csv(REC / "outputs" / "test_metrics_recent_vs_historic.csv")
    st.dataframe(main[["Model", "AP", "AP 95% CI", "AUROC", "F1", "Precision", "Recall", "Brier",
                       "Fit time (s)", "Predict time (s)"]].round(3), hide_index=True, width="stretch")
    st.subheader("Paired comparison with the Random Forest")
    st.dataframe(pd.read_csv(REC / "outputs" / "paired_ap_difference.csv").round(3), hide_index=True, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Authors' original benchmark")
        st.dataframe(pd.read_csv(REC / "outputs" / "official_benchmark_tabiclv2.csv", index_col=0).round(4), width="stretch")
    with col2:
        st.subheader("Breiman and Cutler original code")
        st.dataframe(pd.read_csv(HIST / "outputs" / "stage_b2_comparison.csv")[["Model", "AP", "AUROC"]].round(3),
                     hide_index=True, width="stretch")
    st.subheader("Sensitivity checks")
    st.dataframe(pd.read_csv(REC / "outputs" / "sensitivity_recent_vs_historic.csv").round(3), hide_index=True, width="stretch")
    st.subheader("Figures")
    st.image(str(REC / "outputs" / "figures" / "test_plots_recent_vs_historic.png"))
    st.image(str(REC / "outputs" / "figures" / "time_recent_vs_historic.png"), width=600)
    st.image(str(HIST / "outputs" / "figures" / "feature_importance.png"), width=600)

with tab_about:
    st.markdown("""
**Pipeline:** SMILES text → RDKit check → 8 descriptors (authors' function) → Random Forest and TabICLv2 → FRUITY score → decision.

**Historic model:** Random Forest, scikit-learn, 500 trees, balanced class weights, seed 42. Checked against Breiman and Cutler's original code.

**Recent model:** TabICLv2, official package tabicl 2.2.1 and checkpoint tabicl-classifier-v2-20260212.ckpt, one ensemble member, no tuning.

**Data:** 8,182 molecules, 2,214 FRUITY. Grouped split: 6,517 development and 1,665 locked test molecules.

**Sources**
- Dataset and original code: https://osf.io/vfru6/
- scikit-learn: https://github.com/scikit-learn/scikit-learn
- Breiman and Cutler original code: https://CRAN.R-project.org/package=randomForest
- TabICLv2: https://github.com/soda-inria/tabicl and https://huggingface.co/jingang/TabICL
- RDKit: https://github.com/rdkit/rdkit
""")
