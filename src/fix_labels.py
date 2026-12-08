"""Rectify the noisy labels of the big Indian files (ABP set, Inshorts).

    .venv\\Scripts\\python src\\fix_labels.py

Two independent opinions about every row:
  A  the saved model (trained on MN-DS + real RSS articles, whose section labels are reliable)
  B  a model trained on the same file with 5-fold cross-validation (so it never sees the row it judges)
Rule:
  * label agrees with A                                -> keep
  * label differs, A and B agree, A at least 70% sure  -> relabel to A's class
  * label differs, A at least 50% sure, B disagrees    -> drop the row (cannot be trusted)
  * label differs, A below 50% sure                    -> keep (A is weak on Indian news, so the label is trusted)
The ABP file's vague labels (World, India, Lifestyle, Auto) were skipped before; here they are judged by the same
opinions and kept only where A is at least 70% sure (they supply the missing 'Other' class).
Every change is logged in results/label_fixes.csv for a manual check.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_predict
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newscatalog as nc  # noqa: E402
import prepare_abp as pa  # noqa: E402

RAW = os.path.join(nc.BASE, "data", "raw")
THRESH = 0.7
VAGUE = {"World": "Other", "India": "Other", "Lifestyle": "Other", "Auto": "Other"}


def opinion_a(df):
    b = nc.load_model()
    X = b["vectorizer"].transform([nc.preprocess(nc.compose(t, x, b["title_weight"])) for t, x in zip(df["title"], df["text"])])
    P = b["model"].predict_proba(X)
    cls = np.array(b["classes"])
    return cls[P.argmax(1)], P.max(1)


def opinion_b(df):
    docs = [nc.preprocess(nc.compose(t, x, 4)) for t, x in zip(df["title"], df["text"])]
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True).fit_transform(docs)
    return cross_val_predict(LinearSVC(C=1.0, class_weight="balanced"), X, df["label"], cv=5, n_jobs=1)


def fix(df, name, log):
    df = df.reset_index(drop=True).copy()
    topA, confA = opinion_a(df)
    topB = opinion_b(df)
    df["label_original"] = df["label"]
    agree = topA == df["label"].values
    relabel = (~agree) & (topA == topB) & (confA >= THRESH)
    drop = (~agree) & ~relabel & (confA >= 0.5)   # A fairly sure the label is wrong but B does not confirm: untrustworthy
    # label differs but A is unsure (< 0.5): A is weak on Indian news, so the label is kept
    df.loc[relabel, "label"] = topA[relabel]
    changed = df[relabel | drop].assign(action=np.where(relabel[relabel | drop], "relabel", "drop"),
                                        model_class=topA[relabel | drop], model_conf=confA[relabel | drop].round(3), file=name)
    log.append(changed[["file", "action", "label_original", "model_class", "model_conf", "title", "text"]])
    out = df[~drop].reset_index(drop=True)
    print(f"{name}: {len(df)} rows -> kept {int((~(relabel | drop)).sum())}, relabelled {int(relabel.sum())}, dropped {int(drop.sum())}")
    return out


def vague_abp_rows():
    """ABP rows whose labels were skipped (World, India, Lifestyle, Auto), cleaned the same way as the others."""
    rd = lambda n: pd.read_csv(os.path.join(nc.BASE, f"English_{n}_shc_ldc_lpc.csv")).dropna()
    tr, va, te = rd("train"), rd("valid"), rd("test")
    d = pd.concat([tr, va], ignore_index=True)
    d = d[d["labels"].isin(VAGUE)].copy()
    d["text"] = d["text"].map(pa.clean)
    d = d[~d["text"].str.contains(r"ABP|paid feature|pic\.twitter", regex=True)]
    d = d[d["text"].str.split().str.len() >= pa.MIN_WORDS].drop_duplicates("text")
    d = d[~d["text"].isin(set(pa.clean(x) for x in te["text"]))].reset_index(drop=True)
    d["title"] = d["text"].str.split(r"(?<=[.!?])\s", n=1, regex=True).str[0].str.slice(0, 160)
    d["label"] = d["labels"].map(VAGUE)
    d["source"], d["url"] = "ABP set", "abp-vague-" + d.index.astype(str)
    return d[["title", "text", "label", "source", "url"]]


def main():
    log = []
    abp_tr = pd.read_csv(os.path.join(RAW, "indian_abp_train.csv"))
    abp_te = pd.read_csv(os.path.join(RAW, "indian_abp_test.csv"))
    ins = pd.read_csv(os.path.join(RAW, "indian_inshorts.csv"))
    for d in (abp_tr, abp_te, ins):
        d["title"] = d["title"].fillna("")

    fixed_tr = fix(abp_tr, "abp_train", log)
    fixed_te = fix(abp_te, "abp_test", log)
    fixed_ins = fix(ins, "inshorts", log)

    v = vague_abp_rows()
    topA, confA = opinion_a(v)
    keep = confA >= THRESH
    v = v[keep].assign(label_original="vague", label=topA[keep])
    print(f"ABP vague labels: {len(keep)} rows -> {int(keep.sum())} kept with a confident model label")
    print(v["label"].value_counts().to_string())
    fixed_tr = pd.concat([fixed_tr, v], ignore_index=True)

    fixed_tr.to_csv(os.path.join(RAW, "indian_abp_train_fixed.csv"), index=False)
    fixed_te.to_csv(os.path.join(RAW, "indian_abp_test_fixed.csv"), index=False)
    fixed_ins.to_csv(os.path.join(RAW, "indian_inshorts_fixed.csv"), index=False)
    os.makedirs(os.path.join(nc.BASE, "results"), exist_ok=True)
    pd.concat(log).to_csv(os.path.join(nc.BASE, "results", "label_fixes.csv"), index=False)
    for name, d in (("abp_train_fixed", fixed_tr), ("inshorts_fixed", fixed_ins)):
        print(f"\n{name} class counts:\n" + d["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
