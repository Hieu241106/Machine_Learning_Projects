"""Exploratory data analysis (NumPy + matplotlib for the charts)."""
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data.scripts.data_preparation import load_processed, NUMERIC_FEATURES
from data.scripts.csv_io import write_csv

FIG = ROOT / "outputs/figures"; TAB = ROOT / "outputs/tables"
for p in (FIG, TAB): p.mkdir(parents=True, exist_ok=True)
PAL = {"ham": "#4C78A8", "spam": "#E45756"}
d = load_processed(); y = d["label"]; num = d["numeric"]
col = lambda name: num[:, NUMERIC_FEATURES.index(name)]
ham, spam = y == 0, y == 1

# 1. Class balance and message length
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
counts = {"ham": int(ham.sum()), "spam": int(spam.sum())}
ax[0].bar(counts.keys(), counts.values(), color=[PAL[k] for k in counts]); ax[0].set(title="Class distribution", ylabel="Emails")
for i, v in enumerate(counts.values()): ax[0].text(i, v, f"{v} ({v / len(y):.1%})", ha="center", va="bottom")
bins = np.linspace(0, np.percentile(col("body_len"), 99), 41)
for k, m in (("ham", ham), ("spam", spam)): ax[1].hist(col("body_len")[m], bins=bins, histtype="step", lw=2, color=PAL[k], label=k)
ax[1].set(title="Body length (characters)", xlabel="Characters", ylabel="Emails"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=160); plt.close(fig)

# 2. Character / structure features by class
feats = ["n_exclaim", "n_dollar", "upper_ratio", "n_urls", "digit_ratio", "subject_len"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for a, f in zip(axes.ravel(), feats):
    bp = a.boxplot([col(f)[ham], col(f)[spam]], tick_labels=["ham", "spam"], patch_artist=True, medianprops={"color": "black"})
    for patch, k in zip(bp["boxes"], ("ham", "spam")): patch.set_facecolor(PAL[k])
    a.set_title(f); a.grid(axis="y", alpha=0.3)
fig.suptitle("Character and structure features by class"); fig.tight_layout(); fig.savefig(FIG / "feature_boxplots.png", dpi=160); plt.close(fig)

# 3. Correlation heatmap (Pearson, computed with np.corrcoef)
names = NUMERIC_FEATURES + ["is_free_mail", "label"]
M = np.column_stack([num, d["is_free_mail"], y]); corr = np.corrcoef(M, rowvar=False)
fig, ax = plt.subplots(figsize=(8, 6.5)); im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=40, ha="right"); ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)): ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax); ax.set_title("Correlation heatmap (label: 1 = spam)")
fig.tight_layout(); fig.savefig(FIG / "correlation_heatmap.png", dpi=160); plt.close(fig)

# 4. Most frequent words per class
fig, ax = plt.subplots(1, 2, figsize=(12, 5)); rows = {"class": [], "word": [], "count": []}
for a, cls in zip(ax, ["ham", "spam"]):
    cnt = Counter(w for t, lab in zip(d["text_clean"], d["label_name"]) if lab == cls for w in t.split())
    top = cnt.most_common(15)
    a.barh([w for w, _ in top][::-1], [c for _, c in top][::-1], color=PAL[cls]); a.set(title=f"Top words in {cls}", xlabel="Count")
    for w, c in top: rows["class"].append(cls); rows["word"].append(w); rows["count"].append(c)
fig.tight_layout(); fig.savefig(FIG / "top_words_by_class.png", dpi=160); plt.close(fig)
write_csv(TAB / "top_words_by_class.csv", rows)

# 5. Sender domain type
free = d["is_free_mail"] == 1
share = {"free mail (gmail, yahoo, ...)": spam[free].mean(), "other domain": spam[~free].mean()}
fig, ax = plt.subplots(figsize=(6.5, 3.8)); lab = list(share)
ax.barh(lab, [1 - share[k] for k in lab], color=PAL["ham"], label="ham"); ax.barh(lab, [share[k] for k in lab], left=[1 - share[k] for k in lab], color=PAL["spam"], label="spam")
ax.set(title="Spam share by sender type", xlabel="Share of emails"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "sender_type.png", dpi=160); plt.close(fig)

# Text summary
w = max(len(n) for n in NUMERIC_FEATURES + ["is_free_mail"])
lines = [f"Emails: {len(y)}", f"Spam: {int(spam.sum())} ({spam.mean():.1%})  Ham: {int(ham.sum())}",
         f"Missing values in model inputs: {sum(1 for t in d['text_clean'] if t == '') + int(np.isnan(num).sum())}",
         f"Emails containing HTML: {col('has_html').mean():.1%}", "", "Mean of structure features by class:", f"{'':{w}}  {'ham':>10} {'spam':>10}"]
for n, v in [(n, col(n)) for n in NUMERIC_FEATURES] + [("is_free_mail", d["is_free_mail"].astype(float))]:
    lines.append(f"{n:{w}}  {v[ham].mean():10.3f} {v[spam].mean():10.3f}")
(TAB / "eda_summary.txt").write_text("\n".join(lines)); print("\n".join(lines)); print("Saved EDA figures and tables.")
