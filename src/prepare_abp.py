"""Clean the three English_*_shc_ldc_lpc.csv files (Indian news, 12 labels) into extra training data.

    .venv\Scripts\python src\prepare_abp.py

Steps: join train+valid, remove web boilerplate ('Related Stories', bylines, ...), drop texts under 50 words,
drop exact duplicates, drop any training text that also occurs in the test file (leakage), map labels to our 8
classes (vague labels India/World/Lifestyle/Auto are dropped), keep at most CAP per class.
Output: data/raw/indian_abp_train.csv and data/raw/indian_abp_test.csv (title,text,label,source,url)
"""
import os
import re

import pandas as pd
from ftfy import fix_text

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = BASE
OUT_TR = os.path.join(BASE, "data", "raw", "indian_abp_train.csv")
OUT_TE = os.path.join(BASE, "data", "raw", "indian_abp_test.csv")
MAP = {"Business": "Business", "Health": "Health", "Sports": "Sports", "Education": "Education",
       "Entertainment": "Entertainment", "Technology": "Technology", "Science": "Technology", "Elections": "Politics"}
CAP = 5000
MIN_WORDS = 50

JUNK = [
    r"\(\s*Image\s*Source[^)]*\)", r"Related Stories", r"Top Stories", r"Also Read[^.]*\.?", r"Read More",
    r"By:\s*[^|]{1,60}\|\s*Updated at\s*:\s*[^()]{1,40}\(IST\)",
    r"Updated at\s*:\s*[^()]{1,40}\(IST\)", r"ABP\s+(Live|News|Majha)(\s+Bureau)?", r"Breaking News HIGHLIGHTS:[^.]*\.",
    r"https?://\S+|www\.\S+", r"\S+@\S+\.\S+", r"(?<!\w)@\w+",
]
JUNK_RE = re.compile("|".join(JUNK))


def clean(t):
    t = fix_text(str(t))
    t = re.split(r"Related Stories|Top Stories", t)[0]  # everything after is the page's sidebar of unrelated headlines
    t = JUNK_RE.sub(" ", t)
    t = re.sub(r"(?<=[a-z])(?=[A-Z][a-z]+ [a-z])", " ", t)  # glued sentences like 'Russia.Related' / 'groupOne'
    return " ".join(t.split())


def main():
    rd = lambda n: pd.read_csv(os.path.join(RAW, f"English_{n}_shc_ldc_lpc.csv")).dropna()
    tr, va, te = rd("train"), rd("valid"), rd("test")
    sets = {"train": pd.concat([tr, va], ignore_index=True), "test": te}
    test_texts = set(te["text"])
    out = {}
    for name, d in sets.items():
        d = d[d["labels"].isin(MAP)].copy()
        d["text"] = d["text"].map(clean)
        d = d[~d["text"].str.contains(r"ABP|paid feature|pic\.twitter", regex=True)]  # remaining site-specific text
        d = d[d["text"].str.split().str.len() >= MIN_WORDS].drop_duplicates("text")
        if name == "train":
            d = d[~d["text"].isin(set(clean(x) for x in test_texts))]
        d["label"] = d["labels"].map(MAP)
        d = pd.concat([g.sample(min(len(g), CAP if name == "train" else CAP // 5), random_state=42) for _, g in d.groupby("label")])
        d = d.sample(frac=1, random_state=42).reset_index(drop=True)
        # the files carry one text field: use its first sentence as the headline, keep the full text as the body
        d["title"] = d["text"].str.split(r"(?<=[.!?])\s", n=1, regex=True).str[0].str.slice(0, 160)
        d["source"] = "ABP set"
        d["url"] = f"abp-{name}-" + d.index.astype(str)
        out[name] = d[["title", "text", "label", "source", "url"]]
    out["train"].to_csv(OUT_TR, index=False)
    out["test"].to_csv(OUT_TE, index=False)
    for n, d in out.items():
        print(f"{n}: {len(d)} articles; residual 'ABP' mentions {d['text'].str.contains('ABP').mean():.1%}, "
              f"'Updated at' {d['text'].str.contains('Updated at').mean():.1%}")
        print(d["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
