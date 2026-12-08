"""Collect Indian news articles from newspaper section RSS feeds, labelled by section.

    .venv\\Scripts\\python src\\collect_indian.py              # collect and append to data/raw/indian_news.csv
    .venv\\Scripts\\python src\\collect_indian.py --max 60      # at most 60 new articles per feed

The section a feed belongs to gives the label (e.g. a sports feed -> Sports), so no hand labelling is needed.
Run it again on another day to grow the set; articles already collected (same URL) are skipped.
Please respect each site's terms of use: keep the data for study, do not redistribute it.
"""
import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ftfy import fix_text

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(BASE, "data", "raw", "indian_news.csv")
UA = "Mozilla/5.0 (compatible; NewsCatalogStudentProject/1.0)"
MIN_WORDS = 50
DELAY = 1.0  # seconds between requests to the same site

# (source, feed url, label)
FEEDS = [
    ("The Hindu", "https://www.thehindu.com/sport/feeder/default.rss", "Sports"),
    ("The Hindu", "https://www.thehindu.com/business/feeder/default.rss", "Business"),
    ("The Hindu", "https://www.thehindu.com/sci-tech/feeder/default.rss", "Technology"),
    ("The Hindu", "https://www.thehindu.com/entertainment/feeder/default.rss", "Entertainment"),
    ("The Hindu", "https://www.thehindu.com/education/feeder/default.rss", "Education"),
    ("The Hindu", "https://www.thehindu.com/elections/feeder/default.rss", "Politics"),
    ("The Hindu", "https://www.thehindu.com/news/cities/feeder/default.rss", "Other"),
    ("The Hindu", "https://www.thehindu.com/life-and-style/feeder/default.rss", "Other"),
    ("Indian Express", "https://indianexpress.com/section/sports/cricket/feed/", "Sports"),
    ("Indian Express", "https://indianexpress.com/section/business/feed/", "Business"),
    ("Indian Express", "https://indianexpress.com/section/technology/feed/", "Technology"),
    ("Indian Express", "https://indianexpress.com/section/entertainment/feed/", "Entertainment"),
    ("Indian Express", "https://indianexpress.com/section/political-pulse/feed", "Politics"),
    ("Indian Express", "https://indianexpress.com/section/cities/feed/", "Other"),
    ("Indian Express", "https://indianexpress.com/section/lifestyle/feed/", "Other"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/sports/rssfeed.xml", "Sports"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/cricket/rssfeed.xml", "Sports"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml", "Business"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/technology/rssfeed.xml", "Technology"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/entertainment/rssfeed.xml", "Entertainment"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/lifestyle/health/rssfeed.xml", "Health"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/education/rssfeed.xml", "Education"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/cities/rssfeed.xml", "Other"),
    ("Hindustan Times", "https://www.hindustantimes.com/feeds/rss/world-news/rssfeed.xml", "Other"),
    ("Mint", "https://www.livemint.com/rss/companies", "Business"),
    ("Mint", "https://www.livemint.com/rss/technology", "Technology"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/sports.xml", "Sports"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/politics.xml", "Politics"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/health-and-fitness.xml", "Health"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/education-career.xml", "Education"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/4719161.cms", "Sports"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/4719148.cms", "Sports"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms", "Business"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/66949542.cms", "Technology"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/-2128672765.cms", "Technology"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms", "Entertainment"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/913168846.cms", "Education"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms", "Other"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/-2128838597.cms", "Other"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeeds/2886704.cms", "Other"),
    ("The Hindu", "https://www.thehindu.com/sci-tech/health/feeder/default.rss", "Health"),
    ("The Hindu", "https://www.thehindu.com/sci-tech/science/feeder/default.rss", "Technology"),
    ("The Hindu", "https://www.thehindu.com/sci-tech/technology/feeder/default.rss", "Technology"),
    ("The Hindu", "https://www.thehindu.com/entertainment/movies/feeder/default.rss", "Entertainment"),
    ("The Hindu", "https://www.thehindu.com/sport/cricket/feeder/default.rss", "Sports"),
    ("The Hindu", "https://www.thehindu.com/business/Economy/feeder/default.rss", "Business"),
    ("The Hindu", "https://www.thehindu.com/news/international/feeder/default.rss", "Other"),
    ("Indian Express", "https://indianexpress.com/section/world/feed/", "Other"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/world.xml", "Other"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/movies.xml", "Entertainment"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/business.xml", "Business"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/tech.xml", "Technology"),
    ("News18", "https://www.news18.com/commonfeeds/v1/eng/rss/cricket.xml", "Sports"),
    ("Mint", "https://www.livemint.com/rss/politics", "Politics"),
    ("Mint", "https://www.livemint.com/rss/education", "Education"),
    ("Mint", "https://www.livemint.com/rss/science", "Technology"),
    ("Mint", "https://www.livemint.com/rss/markets", "Business"),
]


def clean(text: str) -> str:
    t = fix_text(str(text))
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"\S+@\S+\.\S+", " ", t)
    t = re.sub(r"(?<!\w)@\w+", " ", t)
    t = re.sub(r"^[A-Z][A-Za-z ,.]{2,40}\s*(\(([A-Za-z ]+)\))?\s*[:\-–—]\s+", "", t)  # simple dateline
    t = re.sub(r"\b(Also Read|READ MORE|Read More|Follow us on|Click here)\b[^.]*\.?", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def feed_items(url: str, session: requests.Session):
    r = session.get(url, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    for it in root.iter("item"):
        link = (it.findtext("link") or "").strip()
        title = (it.findtext("title") or "").strip()
        if link and title:
            yield title, link


def article_text(url: str, session: requests.Session) -> str:
    r = session.get(url, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for s in soup.find_all("script", type="application/ld+json"):  # most news sites publish the body here
        try:
            data = json.loads(s.string or "")
        except Exception:
            continue
        for d in (data if isinstance(data, list) else [data]):
            if isinstance(d, dict) and len(str(d.get("articleBody", "")).split()) >= MIN_WORDS:
                return str(d["articleBody"])
    box = soup.find("article") or soup
    paras = [p.get_text(" ", strip=True) for p in box.find_all("p")]
    return " ".join(p for p in paras if len(p.split()) >= 6)


def collect_site(source: str, feeds: list, seen: set, limit: int):
    rows, s = [], requests.Session()
    s.headers["User-Agent"] = UA
    for _, url, label in feeds:
        got = 0
        try:
            items = list(feed_items(url, s))
        except Exception as e:
            print(f"  skip feed {url}: {e}")
            continue
        for title, link in items:
            if got >= limit:
                break
            if link in seen:
                continue
            time.sleep(DELAY)
            try:
                body = clean(article_text(link, s))
            except Exception:
                continue
            if len(body.split()) < MIN_WORDS:
                continue
            seen.add(link)
            rows.append({"title": clean(title), "text": body, "label": label, "source": source, "url": link})
            got += 1
        print(f"  {source:16s} {label:13s} +{got:3d}  ({urlparse(url).path})")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=40, help="new articles per feed per run")
    args = ap.parse_args()

    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["title", "text", "label", "source", "url"])
    seen = set(old["url"])
    by_site = {}
    for f in FEEDS:
        by_site.setdefault(f[0], []).append(f)
    print(f"{len(old)} articles already collected; fetching from {len(by_site)} sites...")
    with ThreadPoolExecutor(max_workers=len(by_site)) as ex:  # one thread per site keeps each site's pace gentle
        results = list(ex.map(lambda kv: collect_site(kv[0], kv[1], seen, args.max), by_site.items()))
    new = pd.DataFrame([r for rows in results for r in rows])
    df = pd.concat([old, new], ignore_index=True)
    df["_k"] = df["text"].str.lower().str.slice(0, 200)
    df = df.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nAdded {len(df) - len(old)} new articles; total {len(df)} saved to {os.path.relpath(OUT, BASE)}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
