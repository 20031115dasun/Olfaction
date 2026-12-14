"""
STAGE B - Historic implementation: Random Forest on 8 RDKit descriptors, exact FRUITY label.
Follows proposal Sections 4.1-4.3 and 5.3.

Official parts used:
  * scikit-learn RandomForestClassifier (Breiman, 2001 algorithm, official sklearn implementation)
  * Suh et al. (2025) official descriptor function (via fruity_data.py)
  * Suh et al. (2025) official RF recipe, kept as a reference row ("RF official recipe")
"""
import argparse, json, os, platform, sys, time, tracemalloc
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, rdkit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score,
                             recall_score, balanced_accuracy_score, brier_score_loss, accuracy_score,
                             confusion_matrix, precision_recall_curve, roc_curve)

sys.path.insert(0, os.path.dirname(__file__))
from fruity_data import prepare, make_partition, save_partition, DESC, SEED

MODELS = {
    # proposal Section 4.2 recipe (the main historic model)
    "Random Forest (proposal)": lambda: RandomForestClassifier(
        n_estimators=500, max_features="sqrt", bootstrap=True, max_depth=None, min_samples_leaf=1,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    # Suh et al. (2025) official recipe, for reference
    "Random Forest (official recipe)": lambda: RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1),
    # simple reference baselines (proposal Section 4.2)
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=SEED)),
    "Dummy (prevalence)": lambda: DummyClassifier(strategy="prior"),
}
MAIN = "Random Forest (proposal)"


# ------------------------------------------------------------------ helpers
def f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[np.nanargmax(f1)]) if len(th) else 0.5


def scores(y, p, thr):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {"AP": average_precision_score(y, p), "AUROC": roc_auc_score(y, p),
            "F1": f1_score(y, yh, zero_division=0), "Precision": precision_score(y, yh, zero_division=0),
            "Recall": recall_score(y, yh), "Balanced accuracy": balanced_accuracy_score(y, yh),
            "Accuracy": accuracy_score(y, yh), "Brier": brier_score_loss(y, p),
            "Threshold (from dev)": thr, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def group_bootstrap(y, p, groups, n=1000, other=None):
    """95% CI for AP (or AP difference vs `other`), resampling connectivity groups."""
    rng = np.random.default_rng(SEED)
    ug = np.unique(groups)
    pos = {u: i for i, u in enumerate(ug)}
    gi = np.array([pos[x] for x in groups])
    members = [np.where(gi == k)[0] for k in range(len(ug))]
    vals = []
    for _ in range(n):
        s = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        if y[s].min() == y[s].max():
            continue
        v = average_precision_score(y[s], p[s])
        if other is not None:
            v -= average_precision_score(y[s], other[s])
        vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_eval(build, X, y, dev, test, inner):
    oof = np.zeros(len(dev))
    for k in range(5):
        tr, va = dev[inner[dev] != k], dev[inner[dev] == k]
        m = build(); m.fit(X[tr], y[tr])
        oof[np.searchsorted(dev, va)] = m.predict_proba(X[va])[:, 1]
    thr = f1_threshold(y[dev], oof)
    tracemalloc.start()
    t0 = time.perf_counter(); m = build(); m.fit(X[dev], y[dev]); fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); p = m.predict_proba(X[test])[:, 1]; pred_s = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
    return m, p, oof, thr, fit_s, pred_s, peak


# ------------------------------------------------------------------ main
def main(data, out):
    os.makedirs(out, exist_ok=True); fig_dir = f"{out}/figures"; os.makedirs(fig_dir, exist_ok=True)
    df, log = prepare(data)
    part, inner = make_partition(df)
    save_partition(df, part, inner, f"{out}/partition.csv")     # reused later by TabICLv2
    X, y, g = df[DESC].values, df.FRUITY.values, df.group.values
    dev, test = np.where(part == "dev")[0], np.where(part == "test")[0]
    log.update(dev_molecules=len(dev), test_molecules=len(test),
               dev_prevalence=round(float(y[dev].mean()), 4), test_prevalence=round(float(y[test].mean()), 4))

    rows, P, fitted = [], {}, {}
    for name, build in MODELS.items():
        m, p, oof, thr, fit_s, pred_s, peak = fit_eval(build, X, y, dev, test, inner)
        lo, hi = group_bootstrap(y[test], p, g[test])
        r = {"Model": name, **scores(y[test], p, thr), "AP 95% CI": f"[{lo:.3f}, {hi:.3f}]",
             "Dev OOF AP": average_precision_score(y[dev], oof),
             "Fit time (s)": fit_s, "Predict time (s)": pred_s, "Peak traced memory (MB)": peak}
        rows.append(r); P[name] = p; fitted[name] = m
        print(f"{name:34s} AP={r['AP']:.3f} {r['AP 95% CI']}  AUROC={r['AUROC']:.3f}  F1={r['F1']:.3f}")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(f"{out}/test_metrics.csv", index=False)
    lo, hi = group_bootstrap(y[test], P[MAIN], g[test], other=P["Logistic regression"])
    log["AP_difference_RF_minus_LogReg_CI95"] = [round(lo, 4), round(hi, 4)]

    # predictions + saved model for the demo
    pred = df.loc[test, ["canon", "cid", "labels", "FRUITY", "fruit_related_other", "odorless",
                         "shares_desc_vector", "scaffold"]].copy()
    for k, v in P.items():
        pred[k] = v
    pred.to_csv(f"{out}/test_predictions.csv", index=False)
    thr_main = float(res.loc[res.Model == MAIN, "Threshold (from dev)"].iloc[0])
    joblib.dump({"model": fitted[MAIN], "threshold": thr_main, "descriptors": DESC,
                 "train_canon": set(df.canon[dev]), "test_canon": set(df.canon[test]),
                 "desc_min": X[dev].min(0), "desc_max": X[dev].max(0)}, f"{out}/historic_rf_model.joblib")

    # ---------------- figures
    plt.figure(figsize=(5.5, 4.5))
    for k in [m for m in MODELS if not m.startswith("Dummy")]:
        pr, rc, _ = precision_recall_curve(y[test], P[k])
        plt.plot(rc, pr, label=f"{k} (AP {average_precision_score(y[test], P[k]):.3f})")
    plt.axhline(y[test].mean(), ls=":", c="grey", label=f"Chance = prevalence ({y[test].mean():.3f})"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-recall, locked test fold (FRUITY)"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(f"{fig_dir}/pr_curve.png", dpi=200); plt.close()

    plt.figure(figsize=(5.5, 4.5))
    for k in [m for m in MODELS if not m.startswith("Dummy")]:
        fpr, tpr, _ = roc_curve(y[test], P[k]); plt.plot(fpr, tpr, label=f"{k} ({roc_auc_score(y[test], P[k]):.3f})")
    plt.plot([0, 1], [0, 1], ":", c="grey", label="Chance (0.500)"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC, locked test fold"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(f"{fig_dir}/roc_curve.png", dpi=200); plt.close()

    plt.figure(figsize=(5, 4.5))
    for k in [MAIN, "Logistic regression"]:
        fp_, mp_ = calibration_curve(y[test], P[k], n_bins=10, strategy="quantile")
        plt.plot(mp_, fp_, "o-", label=f"{k} (Brier {brier_score_loss(y[test], P[k]):.3f})")
    plt.plot([0, 1], [0, 1], ":", c="grey"); plt.xlabel("Mean predicted score"); plt.ylabel("Observed FRUITY rate")
    plt.title("Calibration, locked test fold"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(f"{fig_dir}/calibration.png", dpi=200); plt.close()

    r = res[res.Model == MAIN].iloc[0]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    plt.figure(figsize=(4, 3.6)); plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["pred not FRUITY", "pred FRUITY"]); plt.yticks([0, 1], ["not FRUITY", "FRUITY"])
    plt.title(f"RF (proposal), threshold {r['Threshold (from dev)']:.2f}"); plt.tight_layout()
    plt.savefig(f"{fig_dir}/confusion_matrix.png", dpi=200); plt.close()

    rf = fitted[MAIN]
    perm = permutation_importance(rf, X[test], y[test], scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"Descriptor": DESC, "Impurity importance": rf.feature_importances_,
                        "Permutation importance (AP drop)": perm.importances_mean,
                        "Permutation std": perm.importances_std}).sort_values("Permutation importance (AP drop)", ascending=False)
    imp.round(4).to_csv(f"{out}/feature_importance.csv", index=False)
    plt.figure(figsize=(5.5, 4)); plt.barh(imp.Descriptor[::-1], imp["Permutation importance (AP drop)"][::-1],
                                          xerr=imp["Permutation std"][::-1])
    plt.xlabel("Drop in test AP when shuffled"); plt.title("RF permutation importance"); plt.tight_layout()
    plt.savefig(f"{fig_dir}/feature_importance.png", dpi=200); plt.close()

    # ---------------- error analysis (Section 5.3)
    p = P[MAIN]; yh = (p >= thr_main).astype(int); yt = y[test]; t = pred
    def sub(mask, name):
        m = np.asarray(mask)
        if m.sum() == 0 or yt[m].min() == yt[m].max():
            return {"Subset": name, "n": int(m.sum()), "positives": int(yt[m].sum())}
        return {"Subset": name, "n": int(m.sum()), "positives": int(yt[m].sum()),
                "AP": average_precision_score(yt[m], p[m]), "AUROC": roc_auc_score(yt[m], p[m])}
    err = pd.DataFrame([
        sub(np.ones(len(t), bool), "All test molecules"),
        sub(~t.shares_desc_vector.values, "Unique descriptor vector"),
        sub(t.shares_desc_vector.values, "Shares descriptor vector with another molecule"),
        sub(~(t.odorless.values & (yt == 0)), "Without ODORLESS negatives"),
        sub(~(t.fruit_related_other.values & (yt == 0)), "Without fruit-word negatives (Apple, Citrus...)"),
    ])
    neg = yt == 0
    err_notes = {
        "false_positives": int(((yh == 1) & neg).sum()),
        "false_positives_with_other_fruit_word": int(((yh == 1) & neg & t.fruit_related_other.values).sum()),
        "fruit_word_negatives_total": int((neg & t.fruit_related_other.values).sum()),
        "false_negatives": int(((yh == 0) & (yt == 1)).sum()),
    }
    err.round(4).to_csv(f"{out}/error_analysis.csv", index=False)
    t2 = t.assign(score=p, predicted=yh)
    t2[(t2.predicted == 1) & (t2.FRUITY == 0)].sort_values("score", ascending=False).head(10)[
        ["canon", "cid", "labels", "score"]].to_csv(f"{out}/top_false_positives.csv", index=False)
    t2[(t2.predicted == 0) & (t2.FRUITY == 1)].sort_values("score").head(10)[
        ["canon", "cid", "labels", "score"]].to_csv(f"{out}/top_false_negatives.csv", index=False)

    # ---------------- sensitivity analyses (declared in advance; RF proposal recipe only)
    sens = []
    def rerun(name, keep_mask=None, group_col="group"):
        d = df if keep_mask is None else df[keep_mask].reset_index(drop=True)
        pt, inn = make_partition(d, group_col=group_col)
        Xd, yd = d[DESC].values, d.FRUITY.values
        dv, ts = np.where(pt == "dev")[0], np.where(pt == "test")[0]
        _, pp, _, th, *_ = fit_eval(MODELS[MAIN], Xd, yd, dv, ts, inn)
        sens.append({"Analysis": name, "Molecules": len(d), "Test n": len(ts),
                     "Test prevalence": yd[ts].mean(), **{k: v for k, v in scores(yd[ts], pp, th).items()
                                                          if k in ("AP", "AUROC", "F1", "Recall", "Precision")}})
    rerun("Main analysis (connectivity groups)")
    rerun("Remove ODORLESS negatives", ~(df.odorless & (df.FRUITY == 0)))
    rerun("Remove fruit-word negatives", ~(df.fruit_related_other & (df.FRUITY == 0)))
    rerun("Scaffold-separated split (Murcko; acyclic = own group)", group_col="scaffold_group")
    pd.DataFrame(sens).round(4).to_csv(f"{out}/sensitivity.csv", index=False)

    log["error_notes"] = err_notes
    log["versions"] = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                       "rdkit": rdkit.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    log["host"] = {"platform": platform.platform(), "cpu_count": os.cpu_count()}
    log["random_seed"] = SEED
    json.dump(log, open(f"{out}/manifest.json", "w"), indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Dataset2_final_w_molblock.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)
