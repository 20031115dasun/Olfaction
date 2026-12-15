# Sources

## Data and code

| Item | Source |
|---|---|
| Paper | Suh, J., Hong, Y. and Park, C. (2025) 'A comparative study of machine learning models on molecular fingerprints for odor decoding', Communications Chemistry, 8, 278. https://doi.org/10.1038/s42004-025-01651-7 |
| Dataset | Dataset2_final_w_molblock.csv from the authors' OSF project. https://osf.io/vfru6/ |
| Authors' code | src/official_suh2025.py, copied unchanged from the authors' notebook on OSF. https://osf.io/vfru6/ |
| Original odour sources | pyrfume-data. https://github.com/pyrfume/pyrfume-data |
| Random Forest algorithm | Breiman, L. (2001) 'Random forests', Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324 |
| Random Forest code | scikit-learn RandomForestClassifier. https://github.com/scikit-learn/scikit-learn |
| Original Random Forest code | Breiman and Cutler's Fortran code, R package randomForest. https://CRAN.R-project.org/package=randomForest |
| Chemistry toolkit | RDKit. https://github.com/rdkit/rdkit |

## Checks

| Check | Result |
|---|---|
| Authors' code compared with the OSF notebook | Identical |
| Published dataset size after the authors' cleaning | 8,681 molecules, same as the paper |
| Published result reproduced with the authors' code | Test AUROC 0.8297 (published 0.8317) |
| Dataset SHA-256 | c82d281a56006c06ca0a6232ee7941124f28439ba7f21850dd326edeceab1415 |
| Raw IFRA labels compared with pyrfume-data | 995 of 1,110 shared molecules identical |
| R randomForest source | Contains Breiman and Cutler's original Fortran (src/rfsub.f) |

## Note on labels

The ifra1 to ifra3 columns are the authors' standardised odour descriptors, built from 10 odour databases and mapped to the IFRA vocabulary. They are not the raw IFRA glossary labels.

## Use of the original code

| Notebook cell | What it contains |
|---|---|
| Cell 1 | The authors' functions, copied unchanged from the OSF notebook (including their comments) |
| Cell 3 | The authors' main block, copied unchanged, with three changes: the file path, only the FRUITY label, and only the Random Forest with their settings (the other feature sets and models are outside this project) |
| Cells 8–16 | scikit-learn RandomForestClassifier, used as provided, with the settings from our proposal |
| Cells 17–20 | Breiman and Cutler's original code through the R package randomForest, used as provided |

Our own code only prepares the data, makes the split, chooses thresholds, scores the results and draws the plots.

## Licences

| Item | Licence |
|---|---|
| Paper (Suh et al., 2025) | CC BY 4.0 |
| Dataset and authors' code (OSF) | Not stated on the OSF page; check the project settings at https://osf.io/vfru6/ |
| scikit-learn | BSD-3-Clause |
| RDKit | BSD-3-Clause |
| R randomForest | GPL-2 or GPL-3 |
