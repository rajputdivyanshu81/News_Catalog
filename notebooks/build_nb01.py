"""Generates 01_data_eda_cleaning.ipynb. Run: python build_nb01.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 1: Data Loading, Cleaning, EDA and Split
**Project:** News Catalog Using NLP

This notebook:
1. Load MN-DS (labelled training data) and `news_article.csv` (unlabelled, classified later by the model)
2. Data quality audit
3. Noise removal (encoding, HTML, URLs, boilerplate, bylines, duplicates, near-duplicates)
4. 8-class label mapping
5. Detailed EDA (graphs saved in `results/figures/`)
6. Bias checks (source bias, length bias) and label-noise detection
7. Balancing and 70/15/15 stratified split
""")

code(r'''
import os, re, csv, html, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ftfy import fix_text
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score, accuracy_score

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

# Project folder = notebooks/ ka parent
BASE = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
RAW, PROC = os.path.join(BASE, "data", "raw"), os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "results", "figures")
for d in (PROC, FIG): os.makedirs(d, exist_ok=True)

def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=120); plt.show(); plt.close()

funnel = []   # cleaning funnel: (step, rows)
print("BASE:", BASE)
''')

md("## 1. Load datasets")
code(r'''
mnds = pd.read_json(os.path.join(RAW, "mnds_train.jsonl"), lines=True)
print("MN-DS:", mnds.shape)
funnel.append(("MN-DS raw", len(mnds)))
mnds[["source", "title", "content", "category_level_1", "category_level_2"]].head(3)
''')

md("""
### `news_article.csv` repair
Commas inside the article text split each row of this CSV across many columns (`Unnamed: 3...171`).
The first field of each row is the title; all other non-empty fields are joined back into the text.
""")
code(r'''
rows = []
with open(os.path.join(RAW, "news_article.csv"), encoding="utf-8", errors="replace", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    for r in reader:
        if not r: continue
        title = r[0]
        rest = [x for x in r[1:] if x.strip() != ""]
        rows.append({"title": title, "text": ", ".join(rest)})
news = pd.DataFrame(rows)
print("news_article.csv repaired:", news.shape)
news.head(3)
''')

md("## 2. Data quality audit")
code(r'''
def audit(df, text_col, name):
    t = df[text_col].fillna("").astype(str)
    wc = t.str.split().str.len()
    rep = {
        "rows": len(df),
        "empty text": int((t.str.strip() == "").sum()),
        "exact duplicate text": int(t.duplicated().sum()),
        "< 50 words": int((wc < 50).sum()),
        "median words": int(wc.median()),
        "max words": int(wc.max()),
        "mojibake (â€ / �)": int(t.str.contains("â€|�", regex=True).sum()),
        "HTML tags": int(t.str.contains(r"<[a-zA-Z/][^>]*>", regex=True).sum()),
        "URLs": int(t.str.contains(r"https?://|www\.", regex=True).sum()),
        "@handles": int(t.str.contains(r"(?<!\w)@\w+", regex=True).sum()),
    }
    print(f"--- {name} ---")
    for k, v in rep.items(): print(f"{k:25s} {v}")
    return rep

audit_mnds_before = audit(mnds, "content", "MN-DS (before)")
audit_news_before = audit(news, "text", "news_article.csv (before)")
''')

md("## 3. Label mapping (17 IPTC categories → 7 + Other)")
code(r'''
LABEL_MAP = {
    "politics": "Politics",
    "sport": "Sports",
    "science and technology": "Technology",
    "economy, business and finance": "Business",
    "education": "Education",
    "arts, culture, entertainment and media": "Entertainment",
    "health": "Health",
}
mnds["label"] = mnds["category_level_1"].map(LABEL_MAP).fillna("Other")
CLASSES = ["Politics", "Sports", "Technology", "Business", "Education", "Entertainment", "Health", "Other"]

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
mnds["category_level_1"].value_counts().plot.barh(ax=ax[0], color="#4C72B0"); ax[0].set_title("Original 17 IPTC categories"); ax[0].invert_yaxis()
mnds["label"].value_counts().reindex(CLASSES).plot.bar(ax=ax[1], color="#DD8452"); ax[1].set_title("Mapped 8 classes (before cleaning)")
ax[0].set_xlabel("Number of articles"); ax[0].set_ylabel("IPTC category")
ax[1].set_xlabel("Class"); ax[1].set_ylabel("Number of articles")
savefig("01_class_distribution_raw.png")
''')

md("## 4. Noise detection: repeated boilerplate sentences")
code(r'''
def split_sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if 25 <= len(s.strip()) <= 300]

def find_boilerplate(texts, min_docs=15):
    counts = {}
    for t in texts:
        for s in set(split_sentences(t)):
            counts[s] = counts.get(s, 0) + 1
    return {s for s, c in counts.items() if c >= min_docs}

bp_mnds = find_boilerplate(mnds["content"].fillna("").astype(str))
bp_news = find_boilerplate(news["text"].fillna("").astype(str))
print("Boilerplate sentences  MN-DS:", len(bp_mnds), "| news_article:", len(bp_news))
for s in list(bp_mnds)[:10]: print("  •", s[:120])
''')

md("## 5. Cleaning pipeline")
code(r'''
URL_RE    = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")
EMAIL_RE  = re.compile(r"\S+@\S+\.\S+")
HANDLE_RE = re.compile(r"(?<!\w)@\w+")
TAG_RE    = re.compile(r"<[^>]+>")
# Source signatures / datelines, e.g. "LONDON (Reuters) -", "(AP) —", "By John Smith |"
DATELINE_RE = re.compile(r"^\s*[A-Z][A-Z .,'-]{2,40}\((?:Reuters|AP|AFP|PA|Xinhua|TASS|Sputnik)\)\s*[-–—]\s*")
AGENCY_RE   = re.compile(r"\((?:Reuters|AP|AFP|PA|Xinhua|TASS|Sputnik)\)\s*[-–—]?", re.I)
BYLINE_RE   = re.compile(r"^\s*By\s+[A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3}\s*[|,\-–—]", re.M)

def clean_text(t, boilerplate=frozenset()):
    if not isinstance(t, str): return ""
    t = fix_text(t)                       # mojibake / encoding fix
    t = html.unescape(t)
    t = TAG_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = HANDLE_RE.sub(" ", t)
    t = DATELINE_RE.sub("", t)
    t = AGENCY_RE.sub(" ", t)
    t = BYLINE_RE.sub("", t)
    if boilerplate:
        t = " ".join(s for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip() not in boilerplate)
    t = re.sub(r"\s+", " ", t).strip()
    return t

mnds["title"] = mnds["title"].fillna("").map(clean_text)
mnds["text"] = mnds["content"].map(lambda x: clean_text(x, bp_mnds))
news["title"] = news["title"].fillna("").map(clean_text)
news["text"] = news["text"].map(lambda x: clean_text(x, bp_news))
print(mnds["text"].iloc[0][:400])
''')

md("## 6. Filters: empty, too short, exact duplicates, near-duplicates")
code(r'''
def wc(s): return s.str.split().str.len()

def filter_df(df, name, min_words=50):
    n0 = len(df)
    df = df[df["text"].str.strip() != ""]
    funnel_local = [("empty removed", len(df))]
    df = df[wc(df["text"]) >= min_words]
    funnel_local.append((f"< {min_words} words removed", len(df)))
    df = df.drop_duplicates("text")
    funnel_local.append(("exact duplicates removed", len(df)))
    # Near-duplicates: TF-IDF cosine similarity > 0.9 (same story from different sources)
    vec = TfidfVectorizer(max_features=30000, stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(df["text"])
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    drop = set()
    for i, (d, j) in enumerate(zip(dist[:, 1], idx[:, 1])):
        if 1 - d > 0.9 and i not in drop and j not in drop:
            drop.add(max(i, j))
    df = df.iloc[[i for i in range(len(df)) if i not in drop]]
    funnel_local.append(("near-duplicates removed", len(df)))
    print(f"{name}: {n0} -> {len(df)}")
    for s, n in funnel_local: print(f"   {s:28s} {n}")
    return df.reset_index(drop=True), funnel_local

mnds, f_m = filter_df(mnds, "MN-DS")
funnel += [("MN-DS " + s, n) for s, n in f_m]
news, f_n = filter_df(news, "news_article.csv")
''')

md("## 7. EDA: text length")
code(r'''
mnds["n_words"] = wc(mnds["text"])
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(mnds["n_words"].clip(upper=3000), bins=60, ax=ax[0]); ax[0].set_title("Article length (words, clipped at 3000)")
sns.boxplot(data=mnds, x="label", y="n_words", order=CLASSES, ax=ax[1], showfliers=False); ax[1].set_title("Length per class"); ax[1].tick_params(axis="x", rotation=30)
ax[0].set_xlabel("Article length (words)"); ax[0].set_ylabel("Number of articles")
ax[1].set_xlabel("Class"); ax[1].set_ylabel("Article length (words)")
savefig("02_length_distribution.png")
print(mnds.groupby("label")["n_words"].describe()[["count", "50%", "mean", "max"]].round(0))
print("95th percentile length:", int(mnds["n_words"].quantile(0.95)), "words  -> used for the neural model max_len")
''')

md("## 8. EDA: top words and distinctive words per class")
code(r'''
STOP = set(ENGLISH_STOP_WORDS) | {"said", "says", "say", "mr", "mrs", "ms", "year", "years", "new", "just", "like", "people", "time"}
cv = CountVectorizer(stop_words=list(STOP), token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=5)
Xc = cv.fit_transform(mnds["text"].str.lower()); vocab = np.array(cv.get_feature_names_out())

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, c in zip(axes.flat, CLASSES):
    m = (mnds["label"] == c).values
    freq = np.asarray(Xc[m].sum(0)).ravel()
    top = freq.argsort()[::-1][:15]
    ax.barh(vocab[top][::-1], freq[top][::-1], color="#55A868"); ax.set_title(c)
fig.supxlabel("Number of times the word occurs in the articles of the class"); fig.supylabel("Word")
savefig("03_top_words_per_class.png")

# Distinctive words (TF-IDF mean per class minus overall mean)
tv = TfidfVectorizer(stop_words=list(STOP), token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=5, sublinear_tf=True)
Xt = tv.fit_transform(mnds["text"].str.lower()); tvocab = np.array(tv.get_feature_names_out())
overall = np.asarray(Xt.mean(0)).ravel()
print("Distinctive words per class:")
for c in CLASSES:
    m = (mnds["label"] == c).values
    score = np.asarray(Xt[m].mean(0)).ravel() - overall
    print(f"  {c:14s}", ", ".join(tvocab[score.argsort()[::-1][:12]]))
''')

code(r'''
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, c in zip(axes.flat, CLASSES):
    txt = " ".join(mnds.loc[mnds["label"] == c, "text"].str.lower())
    wcimg = WordCloud(width=500, height=350, background_color="white", stopwords=STOP, max_words=80, random_state=SEED).generate(txt)
    ax.imshow(wcimg); ax.axis("off"); ax.set_title(c)
savefig("04_wordclouds.png")
''')

md("## 9. EDA: sources (bias check)")
code(r'''
print("Unique sources:", mnds["source"].nunique())
top_src = mnds["source"].value_counts().head(15).index
ct = pd.crosstab(mnds["source"], mnds["label"]).reindex(columns=CLASSES)
plt.figure(figsize=(12, 7))
sns.heatmap(ct.loc[top_src], annot=True, fmt="d", cmap="Blues", cbar_kws={"label": "Number of articles"})
plt.title("Top 15 sources x class"); plt.xlabel("Class"); plt.ylabel("Source")
savefig("05_source_class_heatmap.png")

share = (ct / ct.sum(0)).max(0).round(3)
dom = (ct / ct.sum(0)).idxmax(0)
print("Largest single-source share per class:")
print(pd.DataFrame({"top source": dom, "share": share}))
''')

md("""
## 10. Bias tests
If the category could be predicted from the **source name** or the **article length** alone, the model could learn a shortcut instead of the topic.
""")
code(r'''
y = mnds["label"].values
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
majority = pd.Series(y).value_counts(normalize=True).max()

Xs = OneHotEncoder(handle_unknown="ignore").fit_transform(mnds[["source"]])
p_src = cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=skf)
Xl = np.log1p(mnds[["n_words"]].values)
p_len = cross_val_predict(LogisticRegression(max_iter=2000), Xl, y, cv=skf)

bias = pd.DataFrame({
    "accuracy": [majority, accuracy_score(y, p_src), accuracy_score(y, p_len)],
    "macro_F1": [np.nan, f1_score(y, p_src, average="macro"), f1_score(y, p_len, average="macro")],
}, index=["majority-class baseline", "source-only model", "length-only model"]).round(3)
print(bias)
''')

md("""
## 11. Label-noise detection (confident learning)
5-fold cross-validation gives every article an out-of-fold probability. Articles where the model is more than 80% confident that the label should be different are saved to `label_noise_candidates.csv` for **manual review**. They are not dropped automatically.
""")
code(r'''
tf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
Xtf = tf.fit_transform(mnds["title"] + ". " + mnds["text"])
proba = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced", C=5), Xtf, y, cv=skf, method="predict_proba")
cls_sorted = np.array(sorted(CLASSES))
pred = cls_sorted[proba.argmax(1)]; conf = proba.max(1)
susp = mnds.assign(pred=pred, conf=conf)[(pred != y) & (conf > 0.8)]
print("Out-of-fold macro-F1 (quick sanity check):", round(f1_score(y, pred, average="macro"), 3))
print("Suspicious labels:", len(susp))
susp[["source", "title", "category_level_1", "category_level_2", "label", "pred", "conf"]].sort_values("conf", ascending=False) \
    .to_csv(os.path.join(PROC, "label_noise_candidates.csv"), index=False)
susp[["title", "label", "pred", "conf"]].head(10)
''')

md("## 12. 2D map (TF-IDF → SVD → t-SNE): class vs source clustering")
code(r'''
Z = TruncatedSVD(50, random_state=SEED).fit_transform(Xtf)
emb = TSNE(2, random_state=SEED, init="pca", perplexity=40).fit_transform(Z)
fig, ax = plt.subplots(1, 2, figsize=(18, 7))
sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=mnds["label"], hue_order=CLASSES, s=6, ax=ax[0], palette="tab10"); ax[0].set_title("Colored by class")
src = mnds["source"].where(mnds["source"].isin(mnds["source"].value_counts().head(8).index), "other sources")
sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=src, s=6, ax=ax[1], palette="tab10"); ax[1].set_title("Colored by source (top 8)")
for a in ax: a.legend(markerscale=3, fontsize=8); a.set_xlabel("t-SNE dimension 1"); a.set_ylabel("t-SNE dimension 2")
savefig("06_tsne_class_vs_source.png")
''')

md("## 13. Balancing: downsample the 'Other' class")
code(r'''
OTHER_CAP = 1500
other = mnds[mnds["label"] == "Other"]
# keep an even mix of the 10 IPTC categories inside Other
other_s = other.groupby("category_level_1", group_keys=False).apply(
    lambda g: g.sample(min(len(g), OTHER_CAP // other["category_level_1"].nunique() + 1), random_state=SEED))
other_s = other_s.sample(min(OTHER_CAP, len(other_s)), random_state=SEED)
final = pd.concat([mnds[mnds["label"] != "Other"], other_s]).sample(frac=1, random_state=SEED).reset_index(drop=True)
funnel.append(("Other downsampled (final)", len(final)))

fig, ax = plt.subplots(figsize=(10, 4.5))
pd.DataFrame({"before": mnds["label"].value_counts(), "after": final["label"].value_counts()}).reindex(CLASSES).plot.bar(ax=ax)
ax.set_title("Class distribution before vs after balancing"); ax.set_xlabel("Class"); ax.set_ylabel("Number of articles")
savefig("07_class_balance_before_after.png")
print(final["label"].value_counts().reindex(CLASSES))
print("Imbalance ratio (max/min):", round(final["label"].value_counts().max() / final["label"].value_counts().min(), 2))
''')

md("## 14. Stratified split 70 / 15 / 15 and save")
code(r'''
cols = ["id", "source", "date", "title", "text", "category_level_1", "category_level_2", "label"]
train, temp = train_test_split(final[cols], test_size=0.30, stratify=final["label"], random_state=SEED)
val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
for n, d in [("train", train), ("val", val), ("test", test)]:
    d.to_csv(os.path.join(PROC, f"{n}.csv"), index=False)
    print(f"{n:5s} {len(d):5d}", d["label"].value_counts().reindex(CLASSES).tolist())

news[["title", "text"]].to_csv(os.path.join(PROC, "news_article_clean.csv"), index=False)
print("news_article_clean.csv:", len(news), "rows (category filled in later by the model)")
''')

md("## 15. Cleaning funnel and before/after summary")
code(r'''
fdf = pd.DataFrame(funnel, columns=["step", "rows"])
plt.figure(figsize=(10, 4.5))
plt.barh(fdf["step"][::-1].str.replace("<", "under", regex=False), fdf["rows"][::-1], color="#8172B2")
for i, v in enumerate(fdf["rows"][::-1]): plt.text(v, i, f" {v}", va="center")
plt.title("MN-DS cleaning funnel"); plt.xlabel("Number of articles remaining"); plt.ylabel("Cleaning step")
savefig("08_cleaning_funnel.png")

audit_mnds_after = audit(final, "text", "MN-DS (after)")
audit_news_after = audit(news, "text", "news_article.csv (after)")
summary = pd.DataFrame({"MN-DS before": audit_mnds_before, "MN-DS after": audit_mnds_after,
                        "news before": audit_news_before, "news after": audit_news_after})
summary.to_csv(os.path.join(BASE, "results", "data_quality_summary.csv"))
bias.to_csv(os.path.join(BASE, "results", "bias_tests.csv"))
summary
''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "01_data_eda_cleaning.ipynb")
print("written 01_data_eda_cleaning.ipynb")
