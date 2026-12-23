"""Generates 02_classical_models.ipynb. Run: python build_nb02.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 2: Classical Models
1. Preprocessing (lowercase, stopwords, lemmatization)
2. **Multinomial Naive Bayes, implemented from scratch (NumPy)**, verified against scikit-learn
3. Logistic Regression and Linear SVM (TF-IDF features), tuned on the validation set
4. Test-set evaluation: accuracy, macro-F1, per-class report, confusion matrices
5. Best model saved + `predict()` function
6. Fill in the category of `news_article.csv` with the best model
""")

code(r'''
import os, re, time, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
SEED = 42
sns.set_theme(style="whitegrid")
BASE = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
PROC, FIG = os.path.join(BASE, "data", "processed"), os.path.join(BASE, "results", "figures")
MODELS = os.path.join(BASE, "models"); os.makedirs(MODELS, exist_ok=True)
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=120); plt.show(); plt.close()

CLASSES = ["Politics", "Sports", "Technology", "Business", "Education", "Entertainment", "Health", "Other"]
train = pd.read_csv(os.path.join(PROC, "train.csv"))
val   = pd.read_csv(os.path.join(PROC, "val.csv"))
test  = pd.read_csv(os.path.join(PROC, "test.csv"))
print(len(train), len(val), len(test))
''')

md("## 1. Preprocessing for classical models")
code(r'''
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
from nltk.stem import WordNetLemmatizer
try:
    lemma = WordNetLemmatizer(); lemma.lemmatize("tests"); USE_LEMMA = True
except Exception as e:
    print("WordNet unavailable, skipping lemmatization:", e); USE_LEMMA = False

STOP = set(ENGLISH_STOP_WORDS)
TOKEN_RE = re.compile(r"[a-z]{2,}")

def preprocess(text):
    toks = TOKEN_RE.findall(str(text).lower())
    toks = [t for t in toks if t not in STOP]
    if USE_LEMMA: toks = [lemma.lemmatize(t) for t in toks]
    return " ".join(toks)

for d in (train, val, test):
    d["input"] = (d["title"].fillna("") + ". " + d["text"].fillna("")).map(preprocess)
print(train["input"].iloc[0][:300])
y_tr, y_va, y_te = train["label"].values, val["label"].values, test["label"].values
''')

md("""
## 2. Multinomial Naive Bayes from scratch

For class $c$ and word counts $x$:

$$P(c \\mid x) \\propto P(c) \\prod_w P(w \\mid c)^{x_w}, \\qquad P(w \\mid c) = \\frac{N_{c,w} + \\alpha}{N_c + \\alpha |V|}$$

In log space, to avoid underflow: $\\log P(c) + \\sum_w x_w \\log P(w \\mid c)$. $\\alpha = 1$ is Laplace smoothing, so a word not seen in training does not make the probability zero.
""")
code(r'''
class NaiveBayesScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes, n_feats = len(self.classes_), X.shape[1]
        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_feats))
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.class_log_prior_[i] = np.log(Xc.shape[0] / X.shape[0])
            counts = np.asarray(Xc.sum(axis=0)).ravel() + self.alpha
            self.feature_log_prob_[i] = np.log(counts / counts.sum())
        return self

    def _joint_log_likelihood(self, X):
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)          # numerical stability (log-sum-exp)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._joint_log_likelihood(X).argmax(axis=1)]

cv = CountVectorizer(ngram_range=(1, 1), min_df=2, max_features=50000)
Xc_tr = cv.fit_transform(train["input"]); Xc_va = cv.transform(val["input"]); Xc_te = cv.transform(test["input"])

t0 = time.time(); nb_s = NaiveBayesScratch(alpha=1.0).fit(Xc_tr, y_tr); t_s = time.time() - t0
nb_k = MultinomialNB(alpha=1.0).fit(Xc_tr, y_tr)
p_s, p_k = nb_s.predict(Xc_te), nb_k.predict(Xc_te)
print(f"Scratch NB : acc={accuracy_score(y_te, p_s):.4f}  macroF1={f1_score(y_te, p_s, average='macro'):.4f}  (fit {t_s:.2f}s)")
print(f"sklearn NB : acc={accuracy_score(y_te, p_k):.4f}  macroF1={f1_score(y_te, p_k, average='macro'):.4f}")
print("Predictions identical:", f"{(p_s == p_k).mean()*100:.2f}%")
print("Max |prob difference|:", float(np.abs(nb_s.predict_proba(Xc_te) - nb_k.predict_proba(Xc_te)).max()))
''')

md("## 3. Hyperparameter tuning on the validation set")
code(r'''
results = []   # every config tried
def evaluate(name, params, model, Xtr, Xva):
    t0 = time.time(); model.fit(Xtr, y_tr); fit_t = time.time() - t0
    p = model.predict(Xva)
    results.append({"model": name, **params, "val_acc": accuracy_score(y_va, p),
                    "val_macroF1": f1_score(y_va, p, average="macro"), "fit_sec": round(fit_t, 2)})

# Naive Bayes (scratch): alpha
for a in [0.1, 0.5, 1.0]:
    evaluate("NB (scratch)", {"alpha": a, "ngram": "1-1"}, NaiveBayesScratch(alpha=a), Xc_tr, Xc_va)

# TF-IDF features for LR and SVM: unigram vs uni+bigram
tfidf = {}
for ng in [(1, 1), (1, 2)]:
    v = TfidfVectorizer(ngram_range=ng, min_df=2, max_features=50000, sublinear_tf=True)
    tfidf[ng] = (v, v.fit_transform(train["input"]), None)
    tfidf[ng] = (v, tfidf[ng][1], v.transform(val["input"]))
    for C in [0.1, 1, 10]:
        evaluate("Logistic Regression", {"C": C, "ngram": f"{ng[0]}-{ng[1]}"},
                 LogisticRegression(C=C, max_iter=3000, class_weight="balanced"), tfidf[ng][1], tfidf[ng][2])
        evaluate("Linear SVM", {"C": C, "ngram": f"{ng[0]}-{ng[1]}"},
                 LinearSVC(C=C, class_weight="balanced"), tfidf[ng][1], tfidf[ng][2])

res = pd.DataFrame(results).round(4)
best_cfg = res.loc[res.groupby("model")["val_macroF1"].idxmax()].sort_values("val_macroF1", ascending=False)
res.to_csv(os.path.join(BASE, "results", "classical_tuning.csv"), index=False)
best_cfg
''')

md("## 4. Retrain best config of each model and evaluate on the test set (used only once)")
code(r'''
def ngram_tuple(s): a, b = s.split("-"); return (int(a), int(b))
final_models, test_rows, preds = {}, [], {}

for _, r in best_cfg.iterrows():
    name = r["model"]
    if name == "NB (scratch)":
        vec = CountVectorizer(min_df=2, max_features=50000)
        clf = NaiveBayesScratch(alpha=r["alpha"])
    else:
        vec = TfidfVectorizer(ngram_range=ngram_tuple(r["ngram"]), min_df=2, max_features=50000, sublinear_tf=True)
        clf = (LogisticRegression(C=r["C"], max_iter=3000, class_weight="balanced") if name == "Logistic Regression"
               else CalibratedClassifierCV(LinearSVC(C=r["C"], class_weight="balanced"), cv=5))  # calibrated -> probabilities
    Xtr = vec.fit_transform(train["input"])
    t0 = time.time(); clf.fit(Xtr, y_tr); fit_t = time.time() - t0
    Xte = vec.transform(test["input"])
    t0 = time.time(); p = clf.predict(Xte); pred_t = time.time() - t0
    preds[name] = p; final_models[name] = (vec, clf)
    test_rows.append({"model": name, "test_acc": accuracy_score(y_te, p), "test_macroF1": f1_score(y_te, p, average="macro"),
                      "test_weightedF1": f1_score(y_te, p, average="weighted"), "train_sec": round(fit_t, 2),
                      "articles_per_sec": int(len(test) / max(pred_t, 1e-6))})

comparison = pd.DataFrame(test_rows).sort_values("test_macroF1", ascending=False).round(4)
comparison.to_csv(os.path.join(BASE, "results", "classical_test_comparison.csv"), index=False)
comparison
''')

code(r'''
best_name = comparison.iloc[0]["model"]
print("BEST MODEL:", best_name, "\n")
print(classification_report(y_te, preds[best_name], labels=CLASSES, digits=3))
''')

md("## 5. Confusion matrices and per-class F1")
code(r'''
fig, axes = plt.subplots(1, len(preds), figsize=(7 * len(preds), 6))
for ax, (name, p) in zip(axes, preds.items()):
    cm = confusion_matrix(y_te, p, labels=CLASSES, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=False)
    ax.set_title(f"{name}  (macro-F1 {f1_score(y_te, p, average='macro'):.3f})"); ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.tick_params(axis="x", rotation=45)
savefig("09_confusion_matrices_classical.png")

f1s = pd.DataFrame({n: f1_score(y_te, p, labels=CLASSES, average=None) for n, p in preds.items()}, index=CLASSES)
f1s.plot.bar(figsize=(12, 5)); plt.title("Per-class F1 on test set"); plt.ylim(0, 1); plt.xticks(rotation=30)
plt.xlabel("Class"); plt.ylabel("F1 score")
savefig("10_per_class_f1_classical.png")
f1s.round(3)
''')

md("## 6. Explainability: top words the best linear model uses per class")
code(r'''
vec_lr, lr = final_models["Logistic Regression"]
feat = np.array(vec_lr.get_feature_names_out())
for i, c in enumerate(lr.classes_):
    print(f"{c:14s}", ", ".join(feat[lr.coef_[i].argsort()[::-1][:12]]))
''')

md("## 7. Error analysis: sample of misclassified test articles")
code(r'''
err = test.assign(pred=preds[best_name])
err = err[err["label"] != err["pred"]]
print("Errors:", len(err), "of", len(test))
print(pd.crosstab(err["label"], err["pred"]))
err[["source", "title", "category_level_2", "label", "pred"]].to_csv(os.path.join(BASE, "results", "classical_errors.csv"), index=False)
err[["title", "category_level_2", "label", "pred"]].head(15)
''')

md("## 8. Save best model and build `predict()`")
code(r'''
best_vec, best_clf = final_models[best_name]
# Save the model that has probabilities; scratch NB is saved too for the report
bundle = {"name": best_name, "vectorizer": best_vec, "model": best_clf, "classes": list(best_clf.classes_), "use_lemma": USE_LEMMA}
joblib.dump(bundle, os.path.join(MODELS, "best_classical.joblib"))
joblib.dump({"vectorizer": final_models["NB (scratch)"][0], "model": final_models["NB (scratch)"][1]}, os.path.join(MODELS, "nb_scratch.joblib"))
print("Saved:", os.listdir(MODELS))

UNCERTAIN_T = 0.5
def predict(text, title=""):
    x = best_vec.transform([preprocess(f"{title}. {text}")])
    p = best_clf.predict_proba(x)[0]
    order = p.argsort()[::-1]
    cls = np.array(best_clf.classes_)
    return {"category": cls[order[0]] if p[order[0]] >= UNCERTAIN_T else "Uncertain",
            "top_guess": cls[order[0]], "confidence": round(float(p[order[0]]), 3),
            "probabilities": {cls[i]: round(float(p[i]), 3) for i in order},
            "warning": "Text is short; prediction less reliable" if len(str(text).split()) < 50 else None}

demo = [
    "The national cricket team won the final match by six wickets after a brilliant century from the captain at the stadium.",
    "The central bank raised interest rates by 25 basis points as inflation and oil prices pushed markets lower this quarter.",
    "Students will sit the new board exams in March, the education ministry said, as schools prepare teachers for the revised syllabus.",
    "Researchers at the university developed a new AI chip that uses far less energy, the scientists reported in the study.",
]
for d in demo:
    r = predict(d); print(f"{r['category']:13s} {r['confidence']:.2f}  | {d[:70]}")
''')

md("## 9. Apply the model to `news_article.csv` (fill the category column)")
code(r'''
news = pd.read_csv(os.path.join(PROC, "news_article_clean.csv"))
Xn = best_vec.transform((news["title"].fillna("") + ". " + news["text"].fillna("")).map(preprocess))
P = best_clf.predict_proba(Xn); cls = np.array(best_clf.classes_)
news["top_guess"] = cls[P.argmax(1)]
news["confidence"] = P.max(1).round(3)
news["category"] = np.where(news["confidence"] >= UNCERTAIN_T, news["top_guess"], "Uncertain")
news.to_csv(os.path.join(PROC, "news_article_categorized.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
news["category"].value_counts().plot.bar(ax=ax[0], color="#C44E52"); ax[0].set_title("news_article.csv: predicted categories")
sns.histplot(news["confidence"], bins=40, ax=ax[1]); ax[1].axvline(UNCERTAIN_T, color="k", ls="--"); ax[1].set_title("Confidence distribution")
savefig("11_news_article_predictions.png")
print(news["category"].value_counts())
news[["title", "category", "confidence"]].head(15)
''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "02_classical_models.ipynb")
print("written 02_classical_models.ipynb")
