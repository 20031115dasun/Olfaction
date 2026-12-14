"""
STAGE B2 (part 2) - Score the original Breiman & Cutler forest exactly like Stage B,
and compare it with the scikit-learn forest on the same locked test molecules.

Run after:  Rscript src/stage_b2_original_breiman_rf.R
Then:       python src/stage_b2_compare.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from stage_b_historic_rf import f1_threshold, scores, group_bootstrap

r = pd.read_csv("outputs/stage_b2_original_rf_scores.csv")
dev, test = r[r.set == "dev_oof"], r[r.set == "test"]

# threshold from development out-of-fold scores only (same rule as Stage B)
thr = f1_threshold(dev.FRUITY.values, dev.score.values)
y, p, g = test.FRUITY.values, test.score.values, test.group.values
lo, hi = group_bootstrap(y, p, g)
orig = {"Model": "Random Forest (Breiman & Cutler original, R randomForest)",
        **scores(y, p, thr), "AP 95% CI": f"[{lo:.3f}, {hi:.3f}]"}

# scikit-learn forest from Stage B, matched molecule by molecule
sk = pd.read_csv("outputs/test_predictions.csv")[["canon", "Random Forest (proposal)"]]
m = test.merge(sk, on="canon")
p_sk = m["Random Forest (proposal)"].values
sk_row = pd.read_csv("outputs/test_metrics.csv").query("Model == 'Random Forest (proposal)'").iloc[0].to_dict()
sk_row["Model"] = "Random Forest (scikit-learn, Stage B)"

table = pd.DataFrame([orig, sk_row])[["Model", "AP", "AP 95% CI", "AUROC", "F1", "Precision", "Recall",
                                      "Balanced accuracy", "Brier", "Threshold (from dev)"]]
table.round(4).to_csv("outputs/stage_b2_comparison.csv", index=False)
print(table.round(3).to_string(index=False))

d_lo, d_hi = group_bootstrap(m.FRUITY.values, m.score.values, m.group.values, other=p_sk)
print(f"\nMolecules matched: {len(m)} / {len(test)}")
print(f"Score correlation (original vs scikit-learn): {np.corrcoef(m.score, p_sk)[0, 1]:.3f}")
print(f"AP difference original - scikit-learn: "
      f"{average_precision_score(m.FRUITY, m.score) - average_precision_score(m.FRUITY, p_sk):+.3f} "
      f"(95% CI [{d_lo:.3f}, {d_hi:.3f}])")
