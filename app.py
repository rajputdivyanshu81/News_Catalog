"""News Catalog web app (Gradio).

Run from the project folder:
    .venv\\Scripts\\python app.py
then open http://127.0.0.1:7860

Optional environment variables:
    NEWSCATALOG_HOST   default 127.0.0.1 (use 0.0.0.0 to allow other devices on your network)
    NEWSCATALOG_PORT   default 7860
    NEWSCATALOG_SHARE  set to 1 for a temporary public gradio.live link
"""
import html
import os
import sys

import gradio as gr
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import newscatalog as nc  # noqa: E402

nc.load_model()

# One muted ink colour per section, like a newspaper's section markers.
SECTION_COLOR = {
    "Politics": "#8c2f39", "Sports": "#2f5d50", "Technology": "#2d4a7a", "Business": "#7a5c1e",
    "Education": "#5b4a7a", "Entertainment": "#9a4a2c", "Health": "#3c6e3c", "Other": "#5a5a5a",
    "Uncertain": "#a0711f",
}


def _esc(s):
    return html.escape(str(s if s is not None else ""))


def _pct(x):
    return f"{x * 100:.0f}%"


def _prob_rows(probs, highlight):
    rows = []
    for cat, p in probs.items():
        cls = "row top" if cat == highlight else "row"
        rows.append(
            f"<div class='{cls}'><span class='lbl'>{_esc(cat)}</span>"
            f"<span class='track'><span class='fill' style='width:{p * 100:.1f}%'></span></span>"
            f"<span class='val'>{_pct(p)}</span></div>"
        )
    return "<div class='probs'>" + "".join(rows) + "</div>"


def _result_html(r, note="", words=None):
    cat = r["category"]
    color = SECTION_COLOR.get(cat, "#333")
    if cat == "Uncertain":
        verdict = (f"<p class='sub'>Leaning <b>{_esc(r['top_guess'])}</b> at {_pct(r['confidence'])}, "
                   f"which is under the {_pct(nc.UNCERTAIN_T)} bar we require to file it.</p>")
    else:
        verdict = f"<p class='sub'>Confidence {_pct(r['confidence'])}</p>"
    warn = f"<p class='warn'>{_esc(r['warning'])}</p>" if r["warning"] else ""
    note = f"<p class='note'>{_esc(note)}</p>" if note else ""
    why = ""
    if words:
        lead = "Words pointing to " + _esc(r["top_guess"])
        why = (f"<div class='kicker'>{lead}</div><div class='words'>"
               + "".join(f"<span>{_esc(w)}</span>" for w, _ in words) + "</div>")
    return (f"<div class='result'><div class='kicker'>Filed under</div>"
            f"<div class='section' style='color:{color}'>{_esc(cat)}</div>{verdict}{warn}{why}"
            f"<div class='rule'></div><div class='kicker'>All sections</div>"
            f"{_prob_rows(r['probabilities'], r['top_guess'])}{note}</div>")


EMPTY_RESULT = ("<div class='result empty'><div class='kicker'>Filed under</div>"
                "<p class='sub'>Paste an article on the left and press Classify.</p></div>")


def classify_text(title, text, save):
    if not text or not text.strip():
        return "<div class='result empty'><p class='warn'>Paste the article text first.</p></div>"
    r = nc.predict(text, title or "")
    note = ""
    if save:
        n = nc.add_articles(pd.DataFrame({"title": [title or ""], "text": [text]}), source="User Upload")
        note = "Saved to the catalog." if n else "Already in the catalog, so it was not added again."
    return _result_html(r, note, nc.explain(text, title or "", r["top_guess"], k=8))


def _read_upload(path):
    low = path.lower()
    if low.endswith(".txt"):
        with open(path, encoding="utf-8", errors="replace") as f:
            body = f.read()
        lines = [ln for ln in body.strip().splitlines() if ln.strip()]
        return pd.DataFrame({"title": [lines[0][:200] if lines else ""], "text": [body]}), None
    if low.endswith(".csv"):
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
        except Exception as e:  # malformed CSV
            return None, f"Could not read that CSV ({e})."
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "text" not in df.columns:
            return None, "The CSV needs a column named <code>text</code> (and optionally <code>title</code>)."
        if "title" not in df.columns:
            df["title"] = ""
        return df[["title", "text"]], None
    return None, "Only .txt and .csv files are supported."


def classify_file(file, save):
    if file is None:
        return None, "<p class='warn'>Choose a file first.</p>", None
    path = file if isinstance(file, str) else file.name
    df, err = _read_upload(path)
    if err:
        return None, f"<p class='warn'>{err}</p>", None
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if df.empty:
        return None, "<p class='warn'>No article text found in that file.</p>", None
    pred = nc.predict_many(df["text"].tolist(), df["title"].tolist())
    out = pd.DataFrame({
        "Title": df["title"],
        "Section": pred["category"],
        "Confidence": (pred["confidence"] * 100).round(0).astype(int).astype(str) + "%",
        "Opening": df["text"].str.slice(0, 140) + "…",
    })
    counts = pred["category"].value_counts()
    summary = ", ".join(f"{n} {c}" for c, n in counts.items())
    msg = f"<p class='note'><b>{len(out)}</b> article(s) read: {_esc(summary)}."
    if save:
        n = nc.add_articles(df, source="User Upload")
        msg += f" {n} new to the catalog."
    msg += "</p>"
    out_path = os.path.join(nc.BASE, "results", "upload_predictions.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.concat([df[["title"]], pred[["category", "top_guess", "confidence"]], df[["text"]]], axis=1).to_csv(out_path, index=False)
    return out, msg, out_path


def browse(category, source, keyword):
    df = nc.query(category=category, source=source, keyword=(keyword or "").strip(), limit=300)
    out = pd.DataFrame({
        "#": df["id"],
        "Title": df["title"].fillna(""),
        "Section": df["category"],
        "Confidence": (df["confidence"] * 100).round(0).astype("Int64").astype(str) + "%",
        "Source": df["source"],
    })
    return out, f"<p class='note'>{len(out)} result(s){' (showing the newest 300)' if len(out) == 300 else ''}.</p>"


def _bar_list(df, key):
    if df.empty:
        return "<p class='sub'>Nothing yet.</p>"
    top = df["n"].max()
    rows = []
    for r in df.itertuples():
        name = getattr(r, key)
        color = SECTION_COLOR.get(name, "#333") if key == "category" else "#333"
        rows.append(
            f"<div class='row'><span class='lbl'>{_esc(name)}</span>"
            f"<span class='track'><span class='fill' style='width:{r.n / top * 100:.1f}%;background:{color}'></span></span>"
            f"<span class='val'>{r.n:,}</span></div>"
        )
    return "<div class='probs wide'>" + "".join(rows) + "</div>"


def dashboard():
    s = nc.stats()
    acc = s["accuracy_by_source"]
    uncertain = int(s["by_category"].loc[s["by_category"]["category"] == "Uncertain", "n"].sum())
    figures = [
        (f"{s['total']:,}", "articles in the catalog"),
        (f"{len(s['by_source'])}", "sources"),
        (f"{uncertain:,}", "held back as uncertain"),
    ]
    if not acc.empty:
        best = acc.sort_values("labeled", ascending=False).iloc[0]
        figures.append((_pct(best["accuracy"]), f"correct on {int(best['labeled']):,} labelled test articles"))
        figures.append((_pct(best["filed_accuracy"]), f"correct when confident ({_pct(best['held_back'])} held back)"))
    fig_html = "".join(f"<div class='fig'><div class='num'>{a}</div><div class='cap'>{b}</div></div>" for a, b in figures)
    return (
        f"<div class='figs'>{fig_html}</div>"
        f"<div class='cols'><div><h3>By section</h3>{_bar_list(s['by_category'], 'category')}</div>"
        f"<div><h3>By source</h3>{_bar_list(s['by_source'], 'source')}</div></div>"
        f"<p class='sub small'>Model: {_esc(nc.load_model()['name'])}</p>"
    )


def refresh_sources(current):
    choices = ["All"] + nc.sources()
    return gr.Dropdown(choices=choices, value=current if current in choices else "All")


CSS = """
:root, .dark { --ink:#1a1a1a; --paper:#fbf9f4; --muted:#6b6457; --line:#d9d3c7; --accent:#8c2f39;
  --body-background-fill:#fbf9f4; --background-fill-primary:#fbf9f4; --background-fill-secondary:#f3efe6;
  --block-background-fill:#fbf9f4; --block-border-color:#d9d3c7; --border-color-primary:#d9d3c7;
  --body-text-color:#1a1a1a; --body-text-color-subdued:#6b6457; --block-label-text-color:#6b6457;
  --block-title-text-color:#1a1a1a; --input-background-fill:#fff; --input-border-color:#cfc8ba;
  --checkbox-background-color:#fff; --checkbox-border-color:#8a8274; --table-even-background-fill:#fbf9f4;
  --table-odd-background-fill:#f3efe6; --color-accent:#1a1a1a; --color-accent-soft:#ece7dc; color-scheme: light; }
.dark textarea, .dark input { color: var(--ink) !important; }
html, body, gradio-app, .main, .wrap, .gradio-container { background: var(--paper) !important; color: var(--ink); }
.gradio-container { max-width: 1100px !important; margin: 0 auto !important;
  font-family: 'Source Sans 3', 'Segoe UI', Arial, sans-serif !important; }
.masthead { text-align:center; border-bottom: 3px double var(--ink); padding: 18px 0 10px; margin-bottom: 6px; }
.masthead .dateline { display:flex !important; gap:16px; flex-wrap:wrap; }
.masthead .dateline span { color: var(--muted) !important; }
.masthead h1 { font-family: Georgia, 'Times New Roman', serif; font-size: 44px; font-weight: 700;
  letter-spacing: -0.5px; margin: 0; color: var(--ink); }
.masthead .dateline { display:flex; justify-content:space-between; font-size:12px; text-transform:uppercase;
  letter-spacing:1.5px; color: var(--muted) !important; border-top:1px solid var(--ink); margin-top:10px; padding-top:6px; }
.block, .form { border-radius: 0 !important; box-shadow: none !important; }
button { border-radius: 0 !important; box-shadow: none !important; }
button.primary { background: var(--ink) !important; color: var(--paper) !important; border: 1px solid var(--ink) !important;
  text-transform: uppercase; letter-spacing: 1px; font-size: 13px !important; }
button.primary:hover { background: var(--accent) !important; border-color: var(--accent) !important; }
button.secondary { background: transparent !important; border:1px solid var(--ink) !important; color: var(--ink) !important; }
.tab-container button, button[role='tab'] { font-family: Georgia, serif; font-size: 16px !important; color: var(--muted) !important; }
button[role='tab'][aria-selected='true'] { color: var(--ink) !important; }
textarea, input { border-radius: 0 !important; font-family: Georgia, serif !important; font-size: 15px !important;
  background: #fff !important; }
.result { font-family: Georgia, serif; padding: 4px 4px 4px 22px; border-left: 1px solid var(--line); min-height: 300px; }
.kicker { font-family: 'Segoe UI', Arial, sans-serif; text-transform: uppercase; letter-spacing: 1.5px;
  font-size: 11px; color: var(--muted); margin: 4px 0; }
.section { font-size: 42px; font-weight: 700; line-height: 1.1; margin: 2px 0 6px; }
.sub { color: var(--muted); margin: 0 0 8px; font-size: 15px; }
.small { font-size: 12px; margin-top: 18px; }
.warn { border-left: 3px solid #a0711f; padding: 4px 10px; background: #f6efdf; font-size: 14px; color:#5a4310; }
.note { font-size: 14px; color: var(--ink); }
.words { display:flex; flex-wrap:wrap; gap:6px; margin: 4px 0 6px; }
.words span { font-family:'Segoe UI', Arial, sans-serif; font-size:13px; padding:2px 8px; border:1px solid var(--line);
  background:#fff; color: var(--ink); }
.rule { border-top: 1px solid var(--line); margin: 14px 0 10px; }
.probs .row { display:grid; grid-template-columns: 110px 1fr 44px; gap: 10px; align-items:center;
  font-family:'Segoe UI', Arial, sans-serif; font-size: 13px; padding: 3px 0; color: var(--muted); }
.probs.wide .row { grid-template-columns: 130px 1fr 60px; }
.probs .row.top { color: var(--ink); font-weight: 600; }
.track { height: 8px; background: #ece7dc; display:block; }
.fill { height: 8px; background: #9b9384; display:block; }
.row.top .fill { background: var(--ink); }
.val { text-align: right; font-variant-numeric: tabular-nums; }
.figs { display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); border-top: 2px solid var(--ink);
  border-bottom: 1px solid var(--line); margin: 8px 0 18px; }
.fig { padding: 14px 16px; border-right: 1px solid var(--line); }
.fig:last-child { border-right: none; }
.num { font-family: Georgia, serif; font-size: 34px; font-weight: 700; }
.cap { font-size: 13px; color: var(--muted); }
.cols { display:grid; grid-template-columns: 1fr 1fr; gap: 36px; }
.cols h3 { font-family: Georgia, serif; font-size: 18px; border-bottom: 1px solid var(--ink); padding-bottom: 4px; }
.help { font-size: 14px; color: var(--muted); }
footer { display: none !important; }
@media (max-width: 760px) { .cols { grid-template-columns: 1fr; } .result { border-left: none; padding-left: 0; } }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_none,
)

with gr.Blocks(title="News Catalog") as demo:
    gr.HTML(
        "<div class='masthead'><h1>The News Catalog</h1>"
        "<div class='dateline'><span>Automatic news sorting</span><span>Sorted by machine, checked by you</span>"
        f"<span>{len(nc.CLASSES)} sections · {nc.stats()['total']:,} articles on file</span></div></div>"
    )

    with gr.Tab("Classify"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                t_title = gr.Textbox(label="Headline", placeholder="Optional")
                t_text = gr.Textbox(label="Article", lines=14, placeholder="Paste the full article. Longer text gives a better answer.")
                with gr.Row():
                    t_save = gr.Checkbox(label="Add to catalog", value=False, scale=2, min_width=140)
                    t_clear = gr.Button("Clear", variant="secondary", scale=1, min_width=90)
                    t_btn = gr.Button("Classify", variant="primary", scale=1, min_width=110)
            with gr.Column(scale=2):
                t_out = gr.HTML(EMPTY_RESULT)
        t_btn.click(classify_text, [t_title, t_text, t_save], t_out)
        t_clear.click(lambda: ("", "", EMPTY_RESULT), None, [t_title, t_text, t_out])

    with gr.Tab("Upload"):
        gr.HTML("<p class='help'>A <b>.txt</b> file is read as one article, with its first line as the headline. "
                "A <b>.csv</b> needs a <code>text</code> column; a <code>title</code> column is optional.</p>")
        with gr.Row():
            f_in = gr.File(label="File", file_types=[".txt", ".csv"], scale=3)
            with gr.Column(scale=1):
                f_save = gr.Checkbox(label="Add to catalog", value=True)
                f_btn = gr.Button("Classify file", variant="primary")
        f_msg = gr.HTML()
        f_table = gr.Dataframe(wrap=True, interactive=False)
        f_dl = gr.File(label="Results as CSV")
        f_btn.click(classify_file, [f_in, f_save], [f_table, f_msg, f_dl])

    with gr.Tab("Catalog"):
        with gr.Row():
            b_cat = gr.Dropdown(["All"] + nc.CLASSES + ["Uncertain"], value="All", label="Section")
            b_src = gr.Dropdown(["All"] + nc.sources(), value="All", label="Source")
            b_kw = gr.Textbox(label="Keyword", placeholder="e.g. election")
        b_btn = gr.Button("Search", variant="primary")
        b_msg = gr.HTML()
        b_table = gr.Dataframe(wrap=True, interactive=False)
        for trigger in (b_btn.click, b_kw.submit):
            trigger(browse, [b_cat, b_src, b_kw], [b_table, b_msg])
        b_btn.click(refresh_sources, b_src, b_src)

    with gr.Tab("Overview") as d_tab:
        d_html = gr.HTML()
        d_tab.select(dashboard, None, d_html)
        demo.load(dashboard, None, d_html)

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("NEWSCATALOG_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("NEWSCATALOG_PORT", "7860")),
        share=os.environ.get("NEWSCATALOG_SHARE") == "1",
        theme=THEME,
        css=CSS,
    )
