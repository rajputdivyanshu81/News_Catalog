"""News Catalog core: preprocessing, prediction and the SQLite catalog.

Used by notebooks/04_catalog_app.ipynb and app.py.
"""
import os
import re
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE, "models", "best_classical.joblib")
DB_PATH = os.path.join(BASE, "catalog", "news.db")
CLASSES = ["Politics", "Sports", "Technology", "Business", "Education", "Entertainment", "Health", "Other"]
UNCERTAIN_T = 0.5
MIN_WORDS = 50

# ---------------------------------------------------------------- preprocessing
# Must match Notebook 2 exactly (same steps used when the model was trained).
_STOP = set(ENGLISH_STOP_WORDS)
_TOKEN_RE = re.compile(r"[a-z]{2,}")
def _make_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer
    except ImportError:
        return None
    lem = WordNetLemmatizer()
    for attempt in range(2):
        try:
            lem.lemmatize("tests")
            return lem
        except LookupError:  # WordNet data missing: fetch it once, then retry
            if attempt == 0:
                try:
                    import nltk
                    nltk.download("wordnet", quiet=True)
                    nltk.download("omw-1.4", quiet=True)
                except Exception:
                    return None
    return None


_lemma = _make_lemmatizer()


def preprocess(text: str) -> str:
    toks = [t for t in _TOKEN_RE.findall(str(text).lower()) if t not in _STOP]
    if _lemma is not None:
        toks = [_lemma.lemmatize(t) for t in toks]
    return " ".join(toks)


def compose(title: str, text: str, title_weight: int = 1) -> str:
    """Headline + body as one string. The headline is repeated title_weight times so it counts more."""
    title = str(title or "").strip()
    return (" ".join([title] * max(1, int(title_weight))) + ". " + str(text or "")) if title else ". " + str(text or "")


# ---------------------------------------------------------------- model
_bundle = None


def reset_model():
    """Forget the cached model so the next call reloads it from disk."""
    global _bundle
    _bundle = None


def load_model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
        if _bundle.get("use_lemma") and _lemma is None:
            print("WARNING: model was trained with lemmatization but WordNet is unavailable.")
    return _bundle


def predict(text: str, title: str = "") -> dict:
    """Classify one article. Returns category, confidence, all probabilities and a warning if text is short."""
    b = load_model()
    x = b["vectorizer"].transform([preprocess(compose(title, text, b.get("title_weight", 1)))])
    p = b["model"].predict_proba(x)[0]
    cls = np.array(b["classes"])
    order = p.argsort()[::-1]
    top, conf = cls[order[0]], float(p[order[0]])
    n_words = len(str(text).split())
    return {
        "category": top if conf >= UNCERTAIN_T else "Uncertain",
        "top_guess": top,
        "confidence": round(conf, 3),
        "probabilities": {cls[i]: round(float(p[i]), 3) for i in order},
        "warning": f"Text has only {n_words} words; prediction is less reliable." if n_words < MIN_WORDS else None,
    }


def explain(text: str, title: str = "", category: str = None, k: int = 8) -> list:
    """Words in this article that pushed it most towards `category` (default: the top guess).
    Uses the linear SVM weights averaged over the calibration folds. Returns [(word, weight), ...]."""
    b = load_model()
    x = b["vectorizer"].transform([preprocess(compose(title, text, b.get("title_weight", 1)))])
    classes = list(b["classes"])
    if category is None:
        category = classes[int(b["model"].predict_proba(x)[0].argmax())]
    if category not in classes:
        return []
    ests = [getattr(c, "estimator", None) for c in getattr(b["model"], "calibrated_classifiers_", [])]
    coefs = [e.coef_ for e in ests if e is not None and hasattr(e, "coef_")]
    if not coefs:
        return []
    w = np.mean(coefs, axis=0)[classes.index(category)]
    row = x.tocoo()
    contrib = sorted(((row.data[i] * w[j], j) for i, j in enumerate(row.col)), reverse=True)
    vocab = b["vectorizer"].get_feature_names_out()
    return [(vocab[j], round(float(c), 3)) for c, j in contrib[:k] if c > 0]


def predict_many(texts, titles=None) -> pd.DataFrame:
    b = load_model()
    titles = titles if titles is not None else [""] * len(texts)
    X = b["vectorizer"].transform([preprocess(compose(t, x, b.get("title_weight", 1))) for t, x in zip(titles, texts)])
    P = b["model"].predict_proba(X)
    cls = np.array(b["classes"])
    conf = P.max(1)
    top = cls[P.argmax(1)]
    return pd.DataFrame({"top_guess": top, "confidence": conf.round(3),
                         "category": np.where(conf >= UNCERTAIN_T, top, "Uncertain")})


# ---------------------------------------------------------------- catalog (SQLite)
SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT,
    text          TEXT NOT NULL,
    source        TEXT,
    true_label    TEXT,
    category      TEXT,
    top_guess     TEXT,
    confidence    REAL,
    is_uncertain  INTEGER,
    model_version TEXT,
    added_at      TEXT,
    UNIQUE(title, text)
);
CREATE INDEX IF NOT EXISTS idx_category ON articles(category);
CREATE INDEX IF NOT EXISTS idx_source ON articles(source);
"""


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    return con


def add_articles(df: pd.DataFrame, source: str = None, db_path: str = DB_PATH) -> int:
    """Classify and insert articles. df needs 'text' (and optionally 'title', 'source', 'true_label').
    Duplicates (same title + text) are skipped. Returns number of rows inserted."""
    df = df.copy()
    df["title"] = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""]
    if df.empty:
        return 0
    pred = predict_many(df["text"].tolist(), df["title"].tolist())
    df = df.reset_index(drop=True).join(pred)
    if source is not None or "source" not in df:
        df["source"] = source or "User Upload"
    if "true_label" not in df:
        df["true_label"] = None
    model_version = load_model()["name"]
    now = datetime.now().isoformat(timespec="seconds")
    rows = [(r.title, r.text, r.source, r.true_label, r.category, r.top_guess, float(r.confidence),
             int(r.category == "Uncertain"), model_version, now) for r in df.itertuples()]
    with connect(db_path) as con:
        before = con.total_changes
        con.executemany("""INSERT OR IGNORE INTO articles
            (title, text, source, true_label, category, top_guess, confidence, is_uncertain, model_version, added_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)""", rows)
        return con.total_changes - before


def query(category: str = "All", source: str = "All", keyword: str = "", limit: int = 200,
          db_path: str = DB_PATH) -> pd.DataFrame:
    sql = "SELECT id, title, source, category, confidence, true_label, substr(text,1,300) AS preview FROM articles WHERE 1=1"
    args = []
    if category and category != "All":
        sql += " AND category = ?"; args.append(category)
    if source and source != "All":
        sql += " AND source = ?"; args.append(source)
    if keyword:
        sql += " AND (title LIKE ? OR text LIKE ?)"; args += [f"%{keyword}%"] * 2
    sql += " ORDER BY id DESC LIMIT ?"; args.append(int(limit))
    with connect(db_path) as con:
        return pd.read_sql_query(sql, con, params=args)


def stats(db_path: str = DB_PATH) -> dict:
    with connect(db_path) as con:
        by_cat = pd.read_sql_query("SELECT category, COUNT(*) AS n FROM articles GROUP BY category ORDER BY n DESC", con)
        by_src = pd.read_sql_query("SELECT source, COUNT(*) AS n FROM articles GROUP BY source ORDER BY n DESC", con)
        acc = pd.read_sql_query("""SELECT source, COUNT(*) AS labeled,
                                   ROUND(AVG(CASE WHEN top_guess = true_label THEN 1.0 ELSE 0.0 END), 3) AS accuracy,
                                   ROUND(AVG(CASE WHEN category <> 'Uncertain' THEN (category = true_label) * 1.0 END), 3) AS filed_accuracy,
                                   ROUND(AVG(is_uncertain), 3) AS held_back
                                   FROM articles WHERE true_label IS NOT NULL GROUP BY source""", con)
        total = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    return {"total": total, "by_category": by_cat, "by_source": by_src, "accuracy_by_source": acc}


def sources(db_path: str = DB_PATH) -> list:
    with connect(db_path) as con:
        return [r[0] for r in con.execute("SELECT DISTINCT source FROM articles ORDER BY source")]


def reclassify_all(db_path: str = DB_PATH, batch: int = 2000) -> int:
    """Re-run the current model over every article already in the catalog. Returns rows updated."""
    name = load_model()["name"]
    done = 0
    with connect(db_path) as con:
        ids = [r[0] for r in con.execute("SELECT id FROM articles ORDER BY id")]
        for i in range(0, len(ids), batch):
            chunk = ids[i:i + batch]
            q = f"SELECT id, title, text FROM articles WHERE id IN ({','.join('?' * len(chunk))})"
            df = pd.read_sql_query(q, con, params=chunk)
            pred = predict_many(df["text"].fillna("").tolist(), df["title"].fillna("").tolist())
            con.executemany(
                "UPDATE articles SET category=?, top_guess=?, confidence=?, is_uncertain=?, model_version=? WHERE id=?",
                [(c, g, float(p), int(c == "Uncertain"), name, int(i_)) for c, g, p, i_ in
                 zip(pred["category"], pred["top_guess"], pred["confidence"], df["id"])])
            done += len(df)
    return done
