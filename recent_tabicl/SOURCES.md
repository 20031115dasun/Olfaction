# Sources

## Model and code

| Item | Source |
|---|---|
| Paper | Qu, J., Holzmüller, D., Varoquaux, G. and Le Morvan, M. (2026) 'TabICLv2: A better, faster, scalable, and open tabular foundation model', Proceedings of the 43rd International Conference on Machine Learning, PMLR 306. https://proceedings.mlr.press/v306/qu26a.html |
| Official code | https://github.com/soda-inria/tabicl (version 2.2.1) |
| Official package | https://pypi.org/project/tabicl/ |
| Model weights | tabicl-classifier-v2-20260212.ckpt, https://huggingface.co/jingang/TabICL |
| Tutorial used in the notebook | tutorials/getting_started.py from the official repository |
| Dataset and authors' code | Suh, Hong and Park (2025), https://osf.io/vfru6/ |

## Checks

| Check | Result |
|---|---|
| Downloaded TabICL code compared with the official GitHub repository | Identical |
| PyPI package compared with the GitHub source | Identical |
| Checkpoint SHA-256 | bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0, matches Hugging Face |
| Official tutorial | Ran without changes, accuracy 0.880 |
| Same test molecules as the historic run | Yes |
| Random Forest scores identical to the historic run | Yes |

## Use of the original code

| Notebook cell | What it contains |
|---|---|
| Cell 1 | The official TabICL tutorial (classification part), copied unchanged |
| Cell 3 | The authors' main block (Suh et al., 2025), copied unchanged, with the file path changed, only the FRUITY label, and TabICLv2 in place of their models |
| Cells 5 onwards | TabICLClassifier from the official package, used as provided, with no tuning or fine-tuning |

Our own code only loads the shared split, chooses thresholds, scores the results, measures time and memory and draws the plots.

## Licences

| Item | Licence |
|---|---|
| TabICL code and package | BSD-3-Clause |
| TabICLv2 weights (Hugging Face) | BSD-3-Clause |
| Dataset and authors' code (OSF) | Not stated on the OSF page; check the project settings at https://osf.io/vfru6/ |
