"""Turn the public Inshorts news dataset (Indian news, apache-2.0) into extra training data.

    .venv\Scripts\python src\prepare_inshorts.py            # about 50,000 articles

Download once (96 MB):  data/raw/inshorts_english.csv  from huggingface.co/datasets/shivam9980/Inshorts-english
Each item has a headline, a ~60-word summary and a list of tags. The first tag that maps to one of our 8 classes is used;
vague tags ('national', 'automobile', ...) are skipped. At most CAP articles per class are kept
so that no class dominates. Output: data/raw/indian_inshorts.csv (title,text,label,source,url)
"""
import ast
import os

import pandas as pd
from ftfy import fix_text

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(BASE, "data", "raw", "inshorts_english.csv")
OUT = os.path.join(BASE, "data", "raw", "indian_inshorts.csv")

FIRST_TAG = {
    "politics": "Politics", "sports": "Sports", "business": "Business", "startup": "Business",
    "technology": "Technology", "science": "Technology", "entertainment": "Entertainment",
    "education": "Education", "Health___Fitness": "Health",
    "world": "Other", "miscellaneous": "Other", "travel": "Other", "fashion": "Other", "hatke": "Other",
}
CAP = {"Politics": 7000, "Sports": 7000, "Business": 7000, "Technology": 7000, "Entertainment": 7000,
       "Education": 6000, "Health": 4500, "Other": 8000}


def main():
    d = pd.read_csv(SRC).dropna(subset=["Headline", "Content"])
    def pick(s):  # first tag that maps to one of our classes (skip vague tags such as 'national')
        for t in (ast.literal_eval(s) if isinstance(s, str) else []):
            if t in FIRST_TAG:
                return FIRST_TAG[t]
        return None
    d["label"] = d["News Categories"].map(pick)
    d = d.dropna(subset=["label"]).drop_duplicates("Content")
    d["text"] = d["Content"].map(lambda t: " ".join(fix_text(str(t)).split()))
    d["title"] = d["Headline"].map(lambda t: " ".join(fix_text(str(t)).split()))
    d = d[d["text"].str.split().str.len() >= 30]
    parts = [g.sample(min(len(g), CAP[c]), random_state=42) for c, g in d.groupby("label")]
    out = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    out["source"] = "Inshorts"
    out["url"] = "inshorts-" + out.index.astype(str)
    out[["title", "text", "label", "source", "url"]].to_csv(OUT, index=False)
    print(f"Saved {len(out)} articles to {os.path.relpath(OUT, BASE)}")
    print(out["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
