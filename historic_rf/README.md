# Historic implementation — Random Forest for the FRUITY odour label

CM4604 Research Trends, Task 5 (historic approach) · Group project "Computational Olfaction: Predicting Smell with AI"

## What is inside

```
historic_rf/
├── README.md                     this file (requirements checklist + how to run)
├── requirements.txt
├── run_all.sh                    runs Stage A, B and C in one go (~2 min on a laptop CPU)
├── data/                         put Dataset2_final_w_molblock.csv here (from the OSF archive, data/)
├── src/
│   ├── official_suh2025.py       OFFICIAL Suh et al. (2025) code, copied unchanged (descriptors, metrics, CV runner)
│   ├── fruity_data.py            shared cleaning + FRUITY label + grouped split (re-used later by TabICLv2)
│   ├── stage_a_reproduce_official.py   Stage A: reproduce the published RF result
│   ├── stage_b_historic_rf.py          Stage B: RF under the proposal protocol + figures + error analysis
│   ├── stage_b2_original_breiman_rf.R  Stage B2: same protocol with Breiman & Cutler's ORIGINAL code (R randomForest)
│   ├── stage_b2_compare.py             Stage B2: scores it like Stage B and compares with scikit-learn
│   └── stage_c_predict_smiles.py       Stage C: end-to-end demo, SMILES -> FRUITY score
├── notebooks/01_historic_random_forest.ipynb   viva demo (already executed, outputs shown)
└── outputs/                      results, figures, saved model, partition.csv, manifest.json
```

## Official implementations used

| Part | Official source |
|---|---|
| Dataset | Suh, Hong & Park (2025) OSF archive: `data/Dataset2_final_w_molblock.csv` (sha256 `c82d281a…ab1415`) |
| Descriptors | Suh et al. official `smiles_to_descriptors` (MolWt, NumHDonors, NumHAcceptors, TPSA, MolLogP, NumRotatableBonds, HeavyAtomCount, RingCount) |
| Evaluation code (Stage A) | Suh et al. official `prepare_md_df`, `get_metrics`, `run_binary_models` |
| Algorithm | scikit-learn `RandomForestClassifier` (official implementation of Breiman, 2001) |
| Chemistry toolkit | RDKit (official) |

## How to run

```bash
pip install -r requirements.txt
cp <OSF archive>/data/Dataset2_final_w_molblock.csv data/
bash run_all.sh                         # or open notebooks/01_historic_random_forest.ipynb and Run All
python src/stage_c_predict_smiles.py "CCCC(=O)OCC"     # score any molecule in the viva
```

## Stage B2: the original Breiman & Cutler code (optional, needs R)

```bash
conda create -n rf2001 -c conda-forge r-base r-randomforest -y
conda activate rf2001
Rscript src/stage_b2_original_breiman_rf.R      # run inside the historic_rf folder, after Stage B
conda deactivate
python src/stage_b2_compare.py                  # in your normal Python environment
```

Outputs: `outputs/stage_b2_original_rf_scores.csv`, `outputs/stage_b2_run_info.txt`, `outputs/stage_b2_comparison.csv`.

## Requirements checklist for demonstrating the two methods

### A. From the coursework brief (CM4604 CW1)

| # | Requirement | Historic RF | TabICLv2 |
|---|---|---|---|
| A1 | Task 5: simulate the trend with **existing GitHub / other sources** | ✅ Suh et al. official code + scikit-learn | ⏳ official `soda-inria/tabicl` repo + checkpoint |
| A2 | Two implementations: **one historic, one very recent** | ✅ Random Forest (2001; used in DREAM 2017 and Suh 2025) | ⏳ TabICLv2 (ICML 2026) |
| A3 | Grade A (Implementations, weight 3): **end-to-end prototypes** of historic and current state of the art, integrating existing software | ✅ SMILES → validation → descriptors → model → score → evaluation (Stage C) | ⏳ |
| A4 | Evaluation method: **demonstrate and viva** — must run live | ✅ notebook + `run_all.sh` + one-line predictor | ⏳ |
| A5 | Explain the historic and current state of the art from the software (Grade B–D wording) | ✅ notebook text + figures | ⏳ |
| A6 | Software submitted separately from the 20-page report | ✅ this folder | ⏳ |

### B. From our own proposal (what we promised in Sections 4–6)

| # | Commitment (proposal section) | Historic RF |
|---|---|---|
| B1 | Public Suh et al. data; published 8,681 kept apart from downloaded and final counts (4.1) | ✅ 8,681 reproduced by official cleaning (Stage A); downloaded 8,806; final 8,182 |
| B2 | RDKit parse/sanitise; drop invalid and multi-component; pool repeated identities; keep connectivity groups together (4.1) | ✅ 0 invalid, 593 multi-component removed, 31 pooled, 6,882 groups |
| B3 | Descriptor collisions documented, not deleted (4.1) | ✅ 4,178 molecules share a vector; analysed in error table |
| B4 | Reproducibility manifest: file hash, versions, exclusions (4.1) | ✅ `outputs/manifest.json` |
| B5 | Positive class = exact whole token FRUITY in ifra1–3, case ignored, no synonyms (4.1) | ✅ |
| B6 | Same 8 descriptors for both models; computed once (4.1) | ✅ saved in `outputs/partition.csv` for TabICLv2 |
| B7 | RF: 500 trees, √features, bootstrap, unlimited depth, min leaf 1, balanced_subsample, seed 42 (4.2) | ✅ |
| B8 | Dummy and logistic-regression baselines (4.2) | ✅ (+ official 100-tree recipe as extra reference) |
| B9 | 5-fold StratifiedGroupKFold, seed 42; one locked test fold; grouped OOF on development for threshold (4.2) | ✅ leakage check asserted in code |
| B10 | Test labels never used for fitting, tuning or thresholds (4.2) | ✅ |
| B11 | Readable SMILES → score route + setup notes (4.2) | ✅ Stage C + this README |
| B12 | AP primary; AUROC, precision, recall, F1, balanced accuracy, confusion matrix, Brier, calibration plot; prevalence and n reported (4.3) | ✅ |
| B13 | Uncertainty that respects chemical grouping and pairing (4.3) | ✅ group bootstrap CI; paired CI vs logistic regression (reuse for RF vs TabICLv2) |
| B14 | Wall-clock time and peak memory on the same host (4.3) | ✅ (TabICLv2 must be timed on the same machine) |
| B15 | Error analysis: fruit-word records, descriptor collisions (5.3) | ✅ |
| B16 | Optional scaffold-separated evaluation (5.3) | ✅ |
| B17 | Sensitivity analysis that does not redefine the primary label (4.1) | ✅ ODORLESS and fruit-word negatives removed in separate runs |
| B18 | Published numbers kept separate from our measured ones (5.1, 5.3) | ✅ Stage A vs Stage B clearly split |

## Results of the historic implementation (our own measured run)

**Stage A, official reproduction** (FRUITY, md-rf, test AUROC): published 0.8317 → reproduced **0.8316**.

**Stage B, proposal protocol** (locked test fold, 1,637 molecules, prevalence 0.271):

| Model | AP [95% CI] | AUROC | F1 | Recall | Brier |
|---|---|---|---|---|---|
| Random Forest (proposal) | **0.619** [0.566, 0.672] | 0.785 | 0.579 | 0.680 | 0.161 |
| Random Forest (official recipe) | 0.614 [0.563, 0.667] | 0.789 | 0.598 | 0.670 | 0.175 |
| Logistic regression | 0.540 [0.490, 0.597] | 0.770 | 0.541 | 0.797 | 0.202 |
| Dummy (prevalence) | 0.271 | 0.500 | 0.426 | 1.000 | 0.197 |

Sensitivity (RF): scaffold-separated split AP 0.466 (AUROC 0.700); fruit-word negatives removed AP 0.660; ODORLESS negatives removed AP 0.617.

Note: Stage A uses the authors' 80/20 random split; Stage B uses our stricter grouped split and exact-label rules, so the two numbers are not directly comparable.
