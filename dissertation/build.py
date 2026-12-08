"""Build the dissertation PDF: fill the HTML template, lay it out in headless Chrome, print to PDF.

    ..\.venv\Scripts\python build.py
"""
import os
import re
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FONTDIR = "file:///" + os.path.join(BASE, ".venv", "Lib", "site-packages", "matplotlib", "mpl-data", "fonts", "ttf").replace("\\", "/")
BLANK = "____________"

CONFIG = {
    "TITLE_L1": "News Catalog Using NLP: Automatic",
    "TITLE_L2": "Classification and Cataloguing of News Articles",
    "TITLE_L3": "Using Machine Learning",
    "TITLE_PLAIN": "News Catalog Using NLP: Automatic Classification and Cataloguing of News Articles Using Machine Learning",
    "DEGREE": "Bachelor of Technology",
    "BRANCH": "Computer Science and Engineering",
    "DEPT": "Department of Computer Science and Information Technology",
    "UNIV": "Mahatma Jyotiba Phule Rohilkhand University",
    "CITY": "Bareilly",
    "CITY_FULL": "BAREILLY-243006 (INDIA)",
    "BATCH": "2023-27",
    "SESSION": "2026-27",
    "SUPERVISOR": "Dr. Brajesh Kumar",
    "HOD": BLANK,
    "DATE": BLANK,
    "MEMBERS": ["Divyanshu Rajput", "Akarsh Kushwaha", "Manish Kumar", "Divyanshu Tiwari"],
    "ENROLL": ["240089020054", "240089020045", "240089020064", "240089020055"],
}


def values():
    c = CONFIG
    v = {k: c[k] for k in ("TITLE_L1", "TITLE_L2", "TITLE_L3", "TITLE_PLAIN", "DEGREE", "BRANCH", "DEPT", "UNIV",
                           "CITY", "BATCH", "SESSION", "SUPERVISOR", "HOD", "DATE")}
    v.update({"BRANCH_UPPER": c["BRANCH"].upper(), "DEPT_UPPER": c["DEPT"].upper(), "UNIV_UPPER": c["UNIV"].upper(),
              "CITY_UPPER": c["CITY_FULL"], "SUP_DEPT_LINE": f"{c['DEPT']}, {c['UNIV']}, {c['CITY']}"})
    for i, (m, e) in enumerate(zip(c["MEMBERS"], c["ENROLL"]), 1):
        v[f"M{i}"], v[f"E{i}"] = m, e
    return v


def split_rows():
    proc = os.path.join(BASE, "data", "processed")
    parts = {f: pd.read_csv(os.path.join(proc, f + ".csv"))["label"].value_counts() for f in ("train", "val", "test")}
    df = pd.DataFrame(parts).fillna(0).astype(int)
    df["total"] = df.sum(axis=1)
    df = df.sort_values("total", ascending=False)
    fmt = lambda n: f"{n:,}"
    rows = [f'<tr><td class="l">{c}</td><td class="r">{fmt(r.total)}</td><td class="r">{fmt(r.train)}</td>'
            f'<td class="r">{fmt(r.val)}</td><td class="r">{fmt(r.test)}</td></tr>' for c, r in df.iterrows()]
    t = df.sum()
    rows.append(f'<tr><td class="l"><b>Total</b></td><td class="r"><b>{fmt(t.total)}</b></td><td class="r"><b>{fmt(t.train)}</b></td>'
                f'<td class="r"><b>{fmt(t.val)}</b></td><td class="r"><b>{fmt(t.test)}</b></td></tr>')
    return "\n".join(rows)


def fill(s, v):
    return re.sub(r"\{\{(\w+)\}\}", lambda m: v.get(m.group(1), m.group(0)), s)


def main():
    read = lambda f: open(os.path.join(HERE, f), encoding="utf-8").read()
    v = values()
    content = read("content_1_3.html") + "\n" + read("content_4_6.html")
    v.update({"FRONT": fill(read("front.html"), v), "CONTENT": fill(content, {**v, "SPLIT_ROWS": split_rows()}),
              "FONTDIR": FONTDIR})
    html = fill(read("template.html"), v)
    left = sorted(set(re.findall(r"\{\{(\w+)\}\}", html)))
    if left:
        sys.exit(f"Unfilled placeholders: {left}")
    out_html = os.path.join(HERE, "dissertation.html")
    open(out_html, "w", encoding="utf-8").write(html)
    url = "file:///" + out_html.replace("\\", "/")
    common = [CHROME, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", "--no-pdf-header-footer",
              "--virtual-time-budget=60000", "--run-all-compositor-stages-before-draw"]
    dom = subprocess.run(common + ["--dump-dom", url], capture_output=True, text=True, encoding="utf-8", timeout=300).stdout
    m = lambda k: (re.search(rf'data-{k}="([^"]*)"', dom) or [None, "?"])[1]
    print(f"layout done={m('done')} pages={m('pages')} body pages={m('bodypages')} overflow=[{m('overflow')}]")
    print("unresolved refs:", dom.count(">??<"))
    pdf = os.path.join(HERE, "News_Catalog_Dissertation.pdf")
    subprocess.run(common + [f"--print-to-pdf={pdf}", url], capture_output=True, timeout=300)
    print("PDF:", pdf, os.path.getsize(pdf) if os.path.exists(pdf) else "MISSING")


if __name__ == "__main__":
    main()
