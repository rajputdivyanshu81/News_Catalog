"""Builds the figures and equation images used by the dissertation.

    .venv\\Scripts\\python dissertation\\make_assets.py
Writes into dissertation/assets/.
"""
import glob
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

import newscatalog as nc  # noqa: E402

OUT = os.path.join(HERE, "assets")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 11, "axes.titlesize": 12, "savefig.dpi": 200})
ORDER = ["Politics", "Sports", "Technology", "Business", "Education", "Entertainment", "Health", "Other"]

# ------------------------------------------------------------------ existing project figures
for f in glob.glob(os.path.join(BASE, "results", "figures", "*.png")):
    shutil.copy2(f, OUT)

# ------------------------------------------------------------------ final model on the test set
test = pd.read_csv(os.path.join(BASE, "data", "processed", "test.csv"))
titles, texts = test["title"].fillna("").tolist(), test["text"].fillna("").tolist()
final = nc.predict_many(texts, titles)
y, p_final = test["label"].values, final["top_guess"].values

backups = sorted(glob.glob(os.path.join(BASE, "models", "best_classical.backup-*.joblib")))
old = joblib.load(backups[0])
p_old = old["model"].predict(old["vectorizer"].transform([nc.preprocess(nc.compose(t, x, 1)) for t, x in zip(titles, texts)]))

cm = confusion_matrix(y, p_final, labels=ORDER, normalize="true")
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=1)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > 0.55 else "black")
ax.set_xticks(range(8), ORDER, rotation=40, ha="right")
ax.set_yticks(range(8), ORDER)
ax.set_xlabel("Predicted category")
ax.set_ylabel("True category")
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f_final_confusion.png"))
plt.close(fig)

f1_old = f1_score(y, p_old, labels=ORDER, average=None)
f1_new = f1_score(y, p_final, labels=ORDER, average=None)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
xx = np.arange(8)
ax.bar(xx - 0.2, f1_old, 0.4, label="Baseline Linear SVM (Notebook 2)", color="#9e9e9e")
ax.bar(xx + 0.2, f1_new, 0.4, label="Final model (headline weight 4)", color="#303030")
ax.set_xticks(xx, ORDER, rotation=20)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("F1-score")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f_f1_compare.png"))
plt.close(fig)
pd.DataFrame({"class": ORDER, "f1_baseline": f1_old.round(3), "f1_final": f1_new.round(3)}).to_csv(
    os.path.join(OUT, "f1_compare.csv"), index=False)
print("baseline acc", (p_old == y).mean().round(4), "final acc", (p_final == y).mean().round(4))

# confidence threshold trade-off
conf = final["confidence"].values
ok = p_final == y
ths = np.linspace(0.3, 0.9, 25)
cov = [(conf >= t).mean() for t in ths]
acc = [ok[conf >= t].mean() for t in ths]
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.plot(ths, acc, color="#303030", label="Accuracy on accepted articles")
ax.plot(ths, cov, color="#9e9e9e", ls="--", label="Share of articles accepted")
ax.axvline(0.5, color="black", lw=0.8, ls=":")
ax.text(0.505, 0.62, "threshold = 0.5", fontsize=9)
ax.set_xlabel("Confidence threshold")
ax.set_ylim(0.55, 1.0)
ax.legend(frameon=False, fontsize=9, loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f_threshold.png"))
plt.close(fig)

# catalog after re-classification
s = nc.stats()
bc = s["by_category"].set_index("category")["n"].reindex(ORDER + ["Uncertain"]).fillna(0)
fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.barh(bc.index[::-1], bc.values[::-1], color="#505050")
for i, v in enumerate(bc.values[::-1]):
    ax.text(v + 60, i, f"{int(v):,}", va="center", fontsize=9)
ax.set_xlabel("Articles in catalog")
ax.set_xlim(0, bc.max() * 1.15)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f_catalog.png"))
plt.close(fig)
print(s["by_category"].to_dict("records"), s["total"])


# ------------------------------------------------------------------ block diagrams
def flow(path, rows, size, arrows):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    centers = {}
    for key, (x, yv, w, h, label, fc) in rows.items():
        ax.add_patch(FancyBboxPatch((x - w / 2, yv - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec="#222", lw=0.9))
        ax.text(x, yv, label, ha="center", va="center", fontsize=9, linespacing=1.3)
        centers[key] = (x, yv, w, h)
    for a, b in arrows:
        xa, ya, wa, ha = centers[a]
        xb, yb, wb, hb = centers[b]
        if abs(ya - yb) < 1:
            sgn = 1 if xb > xa else -1
            start, end = (xa + sgn * (wa / 2 + 0.6), ya), (xb - sgn * (wb / 2 + 0.6), yb)
        else:
            start = (xa, ya - ha / 2 - 0.8) if yb < ya else (xa, ya + ha / 2 + 0.8)
            end = (xb, yb + hb / 2 + 0.8) if yb < ya else (xb, yb - hb / 2 - 0.8)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color="#222", lw=0.9))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


W, G = "#ffffff", "#ececec"
flow(os.path.join(OUT, "f_method.png"), {
    "a": (12, 80, 21, 15, "MN-DS dataset\n10,917 articles\n17 IPTC topics", G),
    "b": (37, 80, 21, 15, "Label mapping\n17 topics to\n8 categories", W),
    "c": (62, 80, 21, 15, "Cleaning\nencoding, HTML, URLs,\nbylines, boilerplate", W),
    "d": (87, 80, 21, 15, "Filtering\nshort, duplicate,\nnear-duplicate", W),
    "e": (87, 50, 21, 15, "Balancing and\n70 / 15 / 15\nstratified split", W),
    "f": (62, 50, 21, 15, "Pre-processing\nlower-case, stop words,\nlemmatisation", W),
    "g": (37, 50, 21, 15, "Model training\nNB, LR, SVM,\nTextCNN, BiLSTM", W),
    "h": (12, 50, 21, 15, "Evaluation\naccuracy, macro-F1,\nconfusion matrix", W),
    "i": (12, 20, 21, 15, "Best model\nLinear SVM\n(calibrated)", G),
    "j": (37, 20, 21, 15, "SQLite catalog\n17,322 articles", W),
    "k": (62, 20, 21, 15, "Gradio web app\nclassify, upload,\nsearch, overview", G),
}, (9.0, 4.8), [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "h"), ("h", "i"), ("i", "j"), ("j", "k")])

flow(os.path.join(OUT, "f_system.png"), {
    "u": (12, 78, 20, 14, "User\n(browser)", G),
    "app": (40, 78, 24, 14, "app.py\nGradio interface\n4 tabs", W),
    "core": (72, 78, 26, 14, "newscatalog.py\npreprocess, predict,\nexplain, query", W),
    "model": (72, 44, 26, 14, "best$\\_$classical.joblib\nTF-IDF + calibrated\nLinear SVM", G),
    "db": (40, 44, 24, 14, "catalog/news.db\nSQLite, table\narticles", G),
    "train": (72, 12, 26, 13, "src/train.py\nretrain, evaluate,\nre-classify catalog", W),
    "data": (40, 12, 24, 13, "data/processed\ntrain, val, test", W),
}, (7.6, 4.4), [("u", "app"), ("app", "core"), ("core", "model"), ("core", "db"), ("data", "train"), ("train", "model")])

# ------------------------------------------------------------------ equations (Computer Modern via mathtext)
EQ = {
    "eq_tf": r"$\mathrm{tf}(t,d) = 1 + \log f_{t,d}$",
    "eq_idf": r"$\mathrm{idf}(t) = \log\dfrac{1+N}{1+\mathrm{df}(t)} + 1$",
    "eq_tfidf": r"$w_{t,d} = \mathrm{tf}(t,d)\cdot\mathrm{idf}(t), \qquad \mathbf{x}_d \leftarrow \dfrac{\mathbf{x}_d}{\Vert\mathbf{x}_d\Vert_2}$",
    "eq_nb": r"$\hat{c} = \arg\max_{c}\ \left[\log P(c) + \sum_{w} x_w \log P(w \mid c)\right]$",
    "eq_nb2": r"$P(w \mid c) = \dfrac{N_{c,w} + \alpha}{N_c + \alpha\,|V|}$",
    "eq_lr": r"$P(y=k \mid \mathbf{x}) = \dfrac{\exp(\mathbf{w}_k^{\top}\mathbf{x} + b_k)}{\sum_{j=1}^{K}\exp(\mathbf{w}_j^{\top}\mathbf{x} + b_j)}$",
    "eq_svm": r"$\min_{\mathbf{w},b}\ \dfrac{1}{2}\Vert\mathbf{w}\Vert^2 + C\sum_{i=1}^{n}\max\left(0,\ 1 - y_i(\mathbf{w}^{\top}\mathbf{x}_i + b)\right)$",
    "eq_platt": r"$P(y=1 \mid f) = \dfrac{1}{1 + \exp(A f + B)}$",
    "eq_conv": r"$c_i = \mathrm{ReLU}\left(\mathbf{W}\cdot\mathbf{e}_{i:i+h-1} + b\right), \qquad \hat{c} = \max_i\, c_i$",
    "eq_prec": r"$\mathrm{Precision}_k = \dfrac{TP_k}{TP_k + FP_k}, \qquad \mathrm{Recall}_k = \dfrac{TP_k}{TP_k + FN_k}$",
    "eq_f1": r"$F1_k = \dfrac{2\,\mathrm{Precision}_k\,\mathrm{Recall}_k}{\mathrm{Precision}_k + \mathrm{Recall}_k}, \qquad \mathrm{Macro\!-\!F1} = \dfrac{1}{K}\sum_{k=1}^{K} F1_k$",
    "eq_acc": r"$\mathrm{Accuracy} = \dfrac{1}{n}\sum_{i=1}^{n}\mathbf{1}(\hat{y}_i = y_i)$",
    "eq_cos": r"$\cos(\mathbf{a},\mathbf{b}) = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\Vert\mathbf{a}\Vert\,\Vert\mathbf{b}\Vert}$",
    "eq_explain": r"$s(t) = x_t \cdot \bar{w}_{k,t}, \qquad \bar{w}_{k} = \dfrac{1}{5}\sum_{f=1}^{5}\mathbf{w}^{(f)}_{k}$",
}
for name, tex in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=12)
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
print("assets written to", OUT)
