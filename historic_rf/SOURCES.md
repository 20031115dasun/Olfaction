# Sources and validation — historic implementation (Random Forest)

Checked on 14 Dec 2026.

## 1. Where everything comes from

| Item | Original source | Link |
|---|---|---|
| Paper | Suh, J., Hong, Y. and Park, C. (2025) 'A comparative study of machine learning models on molecular fingerprints for odor decoding', *Communications Chemistry*, 8, 278. CC BY 4.0 | https://doi.org/10.1038/s42004-025-01651-7 |
| Data + code (official) | Authors' Open Science Framework project, named in the paper's Data and Code availability statements | https://osf.io/vfru6/ |
| `data/Dataset2_final_w_molblock.csv` | OSF vfru6 → `data/` (unchanged copy) | https://osf.io/vfru6/ |
| `Dataset1_data_preparation.xlsx` (not in zip; in the OSF archive) | OSF vfru6 → `data/`; shows every preparation step | https://osf.io/vfru6/ |
| Upstream odour sources (10) | pyrfume-data GitHub archive: arctander_1960, aromadb, flavordb, flavornet, goodscents, ifra_2019, leffingwell, sharma_2021a, sharma_2021b, sigma_2014 | https://github.com/pyrfume/pyrfume-data |
| IFRA vocabulary | IFRA Fragrance Ingredient Glossary | https://ifrafragrance.org/priorities/ingredients/glossary |
| `src/official_suh2025.py` | OSF vfru6 → `src/A comparative study ... _code.ipynb`, cell 3, copied without changes | https://osf.io/vfru6/ |
| Stage A loading / split / RF recipe | Same notebook, `# === main ===` block | https://osf.io/vfru6/ |
| Random Forest algorithm | Breiman, L. (2001) 'Random forests', *Machine Learning*, 45, 5–32 | https://doi.org/10.1023/A:1010933404324 |
| Random Forest code | scikit-learn `RandomForestClassifier` (the library the Suh et al. paper used and cites); BSD-3 | https://github.com/scikit-learn/scikit-learn |
| **Original 2001 Random Forest code (Stage B2)** | Breiman & Cutler's Fortran, maintained as the R package `randomForest` ("Fortran original by Leo Breiman and Adele Cutler, R port by Andy Liaw and Matthew Wiener"); GPL ≥ 2. File `src/rfsub.f` is headed "Copyright (C) 2001-7 Leo Breiman and Adele Cutler" and holds the tree-growing routines `buildtree` and `findbestsplit` | https://CRAN.R-project.org/package=randomForest · https://github.com/cran/randomForest · https://www.stat.berkeley.edu/~breiman/RandomForests/ |
| Descriptors / SMILES parsing | RDKit; BSD-3 | https://github.com/rdkit/rdkit |

Note: scikit-learn's Random Forest (Stages A and B) is the standard, maintained implementation of Breiman's algorithm and the one used by the paper we reproduce. It is not Breiman's original Fortran program. Stage B2 runs the original Breiman & Cutler code (R `randomForest`) on the same split, so both can be compared.

The R port's changes to the Fortran, as stated in its header: the main program was rewritten as a C function to be called from R, random numbers come from R's generator, and unused subroutines were removed.

## 2. File fingerprints (SHA-256)

| File | SHA-256 |
|---|---|
| Dataset2_final_w_molblock.csv | `c82d281a56006c06ca0a6232ee7941124f28439ba7f21850dd326edeceab1415` |
| Dataset1_data_preparation.xlsx | `295947d10c26a2401829799761db4d338e001bf326045f5ab25dcc69febee290` |
| A comparative study ... _code.ipynb | `14df6a7ae7c8f46094467c17f7666633739d3c795340c47c63c6ac3c75ab2ea6` |

To compare with OSF yourself: open https://osf.io/vfru6/ → Files → click the file → *Revisions* (shows MD5 and SHA-256).
On a Mac: `shasum -a 256 data/Dataset2_final_w_molblock.csv`.

## 3. What was checked

| Check | Result |
|---|---|
| Paper names OSF vfru6 as the home of all data and code | Yes (Data and Code availability statements) |
| Copied code identical to the authors' notebook | Yes, character for character (5,979 characters) |
| Stage A settings identical to the notebook | Yes: dedup + drop missing molblock, stratify filter (≥2), 80/20 split seed 42, RF 100 trees `class_weight='balanced'` seed 42 |
| Our run matches the authors' saved run log | Yes: 8,681 molecules, split 6,944 / 1,737 |
| Our result matches the published FRUITY md-rf result | Yes: test AUROC 0.8316 vs 0.8317 |
| Dataset size matches the paper | Yes: 8,681 unique odorants after the official cleaning |
| Descriptor list matches the paper | Yes: MolWt, H donors, H acceptors, TPSA, MolLogP, rotatable bonds, heavy atoms, ring count |
| All 10 upstream sources exist in pyrfume-data | Yes |
| Raw IFRA labels in the workbook match pyrfume `ifra_2019/behavior.csv` | 995 / 1,110 shared molecules identical (89.6%); the rest differ only after the authors' cleaning |

## 4. Important for the report

The `ifra1–ifra3` columns in Dataset2 are the authors' **final standardised descriptors** (workbook sheet "6. Final_3_descriptors"), built from all 10 sources and mapped to the IFRA vocabulary. They are **not** the raw IFRA glossary labels.
Example: acetaldehyde (CID 177) is *Fruity, Apple, Aldehydic* in the raw IFRA file, but *Others, Pungent, Musty* in Dataset2.
So write "FRUITY as recorded in the Suh et al. (2025) standardised descriptors", not "FRUITY in the IFRA glossary".
