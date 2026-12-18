# Sources

| Item | Source |
|---|---|
| Paper | Suh, J., Hong, Y. and Park, C. (2025) 'A comparative study of machine learning models on molecular fingerprints for odor decoding', Communications Chemistry, 8, 278. https://doi.org/10.1038/s42004-025-01651-7 |
| Dataset and authors' code | https://osf.io/vfru6/ (Dataset2_final_w_molblock.csv and the authors' notebook) |
| XGBoost | Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', KDD 2016. https://doi.org/10.1145/2939672.2939785 |

## Use of the original code

| Notebook cell | What it contains |
|---|---|
| src/official_suh2025.py | The authors' functions, copied unchanged (only the import block added) |
| Cell 2 | The authors' main block, copied unchanged, with the file path changed, only the Morgan fingerprint features, only their XGBoost model and only the FRUITY label |
| Cell 4 | The same run for every label (optional) |
| Cell 5 | The authors' XGBoost settings and training split, used to score new molecules |

Nothing is tuned or changed. Our own code only prints and saves the results.
