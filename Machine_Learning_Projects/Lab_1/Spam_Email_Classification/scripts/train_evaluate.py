"""Train, tune and evaluate the five classifiers. Everything (features, models, metrics, split, cross-validation,
grid search) is implemented with NumPy in model/; matplotlib is only used to draw the charts."""
from pathlib import Path
import sys, json, time, pickle
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data.scripts.data_preparation import load_processed
from data.scripts.csv_io import write_csv
from model.features import FeatureBuilder
from model.metrics import accuracy, precision, recall, f1, roc_auc, roc_curve, confusion_matrix
from model.selection import take, stratified_split, stratified_kfold, build_fold_cache, grid_search, representation
from model.algorithms import logistic_regression as lr, svm, naive_bayes as nb, random_forest as rf, gradient_boosting as gb
SEED = 42
FIG = ROOT / "outputs/figures"; TAB = ROOT / "outputs/tables"; MODEL = ROOT / "model/saved_models"
for p in (FIG, TAB, MODEL): p.mkdir(parents=True, exist_ok=True)

data = load_processed(); y = data["label"]
tr, te = stratified_split(y, test_size=0.2, seed=SEED)
d_tr, d_te, y_tr, y_te = take(data, tr), take(data, te), y[tr], y[te]
print(f"Train: {len(tr)}  Test: {len(te)}  (spam share train {y_tr.mean():.1%}, test {y_te.mean():.1%})")

MODULES = {"Logistic Regression": lr, "SVM (linear)": svm, "Naive Bayes": nb, "Random Forest": rf, "Gradient Boosting": gb}
folds = stratified_kfold(y_tr, 5, SEED)
print("Building cross-validation feature matrices (TF-IDF fitted on each training fold only) ...", flush=True)
cache = build_fold_cache(d_tr, y_tr, folds)
fb = FeatureBuilder().fit(d_tr)                                   # final feature builder: training split only
X_tr, B_tr = fb.transform_both(d_tr); X_te, B_te = fb.transform_both(d_te)
print(f"Dense features: {X_tr.shape[1]} | binary tree features: {B_tr.shape[1]}")

fitted, rows, scores, preds = {}, [], {}, {}
for name, mod in MODULES.items():
    t0 = time.time(); print(f"{name}: grid search (5-fold CV, F1)", flush=True)
    params, cv_f1 = grid_search(mod, cache, SEED)
    model = mod.build_model(SEED, **params)
    model.fit(representation(model, X_tr, B_tr), y_tr)
    Xt = representation(model, X_te, B_te); pred = model.predict(Xt); s = model.spam_score(Xt)
    fitted[name], scores[name], preds[name] = model, s, pred
    rows.append({"Algorithm": name, "Best_params": json.dumps(params), "CV_F1_train": cv_f1, "Accuracy": accuracy(y_te, pred),
                 "Precision": precision(y_te, pred), "Recall": recall(y_te, pred), "F1": f1(y_te, pred), "ROC_AUC": roc_auc(y_te, s), "Seconds": time.time() - t0})
    r = rows[-1]; print(f"  -> best {params} CV-F1={cv_f1:.4f} | test acc={r['Accuracy']:.4f} P={r['Precision']:.4f} R={r['Recall']:.4f} F1={r['F1']:.4f}", flush=True)
write_csv(TAB / "model_comparison.csv", {k: [r[k] for r in rows] for k in rows[0]})

# Primary model: highest cross-validated F1 on the TRAINING set (the test set is not used for selection)
main_name = max(rows, key=lambda r: r["CV_F1_train"])["Algorithm"]; main = fitted[main_name]
print("Primary model:", main_name)

# Figures: metric comparison, confusion matrices, ROC curves
metrics = ["Accuracy", "Precision", "Recall", "F1"]; names = list(MODULES)
fig, ax = plt.subplots(figsize=(10, 4.5)); w = 0.2; x = np.arange(len(names))
for i, m in enumerate(metrics): ax.bar(x + (i - 1.5) * w, [r[m] for r in rows], w, label=m)
ax.set_xticks(x, names, rotation=20); ax.set(title="Test-set performance by algorithm", ylabel="Score", ylim=(max(0.0, min(r[m] for r in rows for m in metrics) - 0.05), 1.005))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4); fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=160); plt.close(fig)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for a, name in zip(axes.ravel(), names):
    cm = confusion_matrix(y_te, preds[name]); a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks([0, 1], ["ham", "spam"]); a.set_yticks([0, 1], ["ham", "spam"]); a.set(title=name, xlabel="Predicted", ylabel="Actual")
axes.ravel()[-1].axis("off"); fig.tight_layout(); fig.savefig(FIG / "confusion_matrices.png", dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, r in zip(names, rows):
    fpr, tpr = roc_curve(y_te, scores[name]); ax.plot(fpr, tpr, label=f"{name} (AUC={r['ROC_AUC']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate"); ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "roc_curves.png", dpi=160); plt.close(fig)

# Interpretability: strongest coefficients of a separate, well-regularised Logistic Regression (C=1).
# (The tuned model uses a large C that also memorises noise, so its coefficients are not readable.)
lr1 = lr.build_model(SEED, C=1.0).fit(X_tr, y_tr)
order = np.argsort(lr1.coef_); idx = np.r_[order[:15], order[-15:]]
fnames = [fb.feature_names_[i].split(":", 1)[-1] for i in idx]; vals = lr1.coef_[idx]
fig, ax = plt.subplots(figsize=(8, 8)); ax.barh(fnames, vals, color=["#4C78A8" if v < 0 else "#E45756" for v in vals])
ax.set(title="Logistic Regression (C=1): strongest features\n(red = pushes towards spam, blue = towards ham)", xlabel="Coefficient")
fig.tight_layout(); fig.savefig(FIG / "top_features_logreg.png", dpi=160); plt.close(fig)
desc = np.argsort(-vals)
write_csv(TAB / "top_features_logreg.csv", {"feature": [fnames[i] for i in desc], "coefficient": vals[desc]})

# Error analysis for the primary model
pm, ps = preds[main_name], scores[main_name]
out = {"email_id": d_te["email_id"], "sender": d_te["sender"], "subject": d_te["subject"], "label_name": d_te["label_name"],
       "Predicted": np.where(pm == 1, "spam", "ham"), "Spam_score": np.round(ps, 4)}
write_csv(TAB / "test_predictions.csv", out)
wrong = np.flatnonzero(pm != y_te); write_csv(TAB / "misclassified_emails.csv", {k: [v[i] for i in wrong] for k, v in out.items()})

# Persist builder + classifier for deployment (pickle from the standard library)
with open(MODEL / "spam_classifier.pkl", "wb") as f: pickle.dump({"builder": fb, "model": main, "name": main_name}, f)
summary = {"rows": len(y), "train_rows": len(tr), "test_rows": len(te), "main_model": main_name, "libraries": "numpy only (matplotlib for charts)",
           "selection_rule": "highest 5-fold cross-validated F1 on the training set", "metrics": rows}
(MODEL / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(f"{'Algorithm':20s} {'CV_F1':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'Sec':>6}")
for r in rows: print(f"{r['Algorithm']:20s} {r['CV_F1_train']:7.4f} {r['Accuracy']:7.4f} {r['Precision']:7.4f} {r['Recall']:7.4f} {r['F1']:7.4f} {r['ROC_AUC']:7.4f} {r['Seconds']:6.1f}")
print("Misclassified by primary model:", len(wrong), "of", len(y_te))
