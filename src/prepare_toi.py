"""Extra Indian training data from two public datasets.

    .venv\\Scripts\\python src\\prepare_toi.py

1. Times of India headlines (Kulkarni 2020, Harvard Dataverse doi:10.7910/DVN/DPQMQH, CC0):
   data/raw/india-news-headlines.csv. 3.3 million headlines with the newspaper section code
   (sports.cricket, business.india-business, city.mumbai ...). The section gives the label.
   Only 2015-2020 headlines are used, at most CAP per class.
2. Indian financial news (huggingface.co/datasets/kdave/Indian_Financial_News):
   data/raw/indian_financial_news.csv. Full business articles; FIN_N are used as Business.

Output: data/raw/indian_toi.csv and data/raw/indian_fin.csv (title,text,label,source,url)
"""
import os
import re

import pandas as pd
from ftfy import fix_text

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(BASE, "data", "raw")
CAP = 8000
FIN_N = 4000


def toi_label(code: str):
    c = str(code).lower()
    top = c.split(".")[0]
    if top in ("sports", "cricket"):
        return "Sports"
    if top == "business":
        return "Business"
    if top in ("tech", "gadgets-news", "gadgets-special") or c.startswith("home.science"):
        return "Technology"
    if top in ("entertainment", "tv"):
        return "Entertainment"
    if c.startswith("home.education") or top == "education":
        return "Education"
    if c.startswith("life-style.health-fitness"):
        return "Health"
    if top in ("elections", "politics") or top.startswith("assembly-elections") or top.startswith("lok-sabha"):
        return "Politics"
    if top in ("world", "city") or (top == "life-style" and "health" not in c):
        return "Other"
    return None  # 'india', 'unknown', 'home', 'edit-page' ... are mixed topics: skipped


def toi():
    d = pd.read_csv(os.path.join(RAW, "india-news-headlines.csv"), dtype=str).dropna()
    d = d[d["publish_date"] >= "20150101"]
    d["label"] = d["headline_category"].map(toi_label)
    d = d.dropna(subset=["label"])
    d["title"] = d["headline_text"].map(lambda t: " ".join(fix_text(t).split()))
    d = d[d["title"].str.split().str.len() >= 5].drop_duplicates("title")
    # for Other, spread the sample over world news, lifestyle and many cities, not one big city
    parts = []
    for lab, g in d.groupby("label"):
        if lab == "Other":
            g = g.groupby(g["headline_category"].str.split(".").str[:2].str.join("."), group_keys=False).apply(
                lambda x: x.sample(min(len(x), 400), random_state=42))
        parts.append(g.sample(min(len(g), CAP), random_state=42))
    out = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    out["text"] = ""          # headline only; the model repeats the headline, so it still carries the topic
    out["source"] = "TOI headlines"
    out["url"] = "toi-" + out["headline_category"] + "-" + out.index.astype(str)
    out = out[["title", "text", "label", "source", "url"]]
    out.to_csv(os.path.join(RAW, "indian_toi.csv"), index=False)
    print(f"TOI headlines: {len(out)}")
    print(out["label"].value_counts().to_string())


def fin():
    d = pd.read_csv(os.path.join(RAW, "indian_financial_news.csv")).dropna(subset=["Content"])
    d["text"] = d["Content"].map(lambda t: " ".join(re.sub(r"https?://\S+", " ", fix_text(str(t))).split()))
    d = d[d["text"].str.split().str.len() >= 50].drop_duplicates("text")
    d = d.sample(min(len(d), FIN_N), random_state=42).reset_index(drop=True)
    d["title"] = d["URL"].map(lambda u: re.sub(r"[-_]", " ", re.sub(r"-\d+\.html$", "", str(u).rstrip("/").split("/")[-1])).strip())
    d["label"] = "Business"
    d["source"] = "Indian Financial News"
    d["url"] = d["URL"]
    d[["title", "text", "label", "source", "url"]].to_csv(os.path.join(RAW, "indian_fin.csv"), index=False)
    print(f"Indian financial news: {len(d)} Business articles")


if __name__ == "__main__":
    toi()
    fin()
