"""Generates 04_catalog.ipynb. Run: python build_nb04.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 4: News Catalog (SQLite)
1. Best model (Linear SVM) load karke `predict()` test karna
2. SQLite catalog banana aur articles add karna (MN-DS test set + `news_article.csv`)
3. Catalog queries: category, source, keyword
4. Catalog statistics aur graphs

Web app ke liye project folder mein `app.py` chalao (README dekho).
""")

code(r'''
import os, sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
BASE = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, os.path.join(BASE, "src"))
import newscatalog as nc
sns.set_theme(style="whitegrid")
FIG = os.path.join(BASE, "results", "figures")
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=120); plt.show(); plt.close()
print("Model:", nc.load_model()["name"], "| DB:", nc.DB_PATH)
''')

md("## 1. Predict a single article")
code(r'''
article = """The national football team secured a place in the World Cup final after a dramatic penalty shootout
on Sunday night. The coach praised the goalkeeper, who saved two penalties, and said the squad would now
focus on recovery before the final match at the stadium next week. Fans celebrated across the country as the
team reached its first final in two decades, and the captain dedicated the win to supporters."""
r = nc.predict(article)
print("Category:", r["category"], "| confidence:", r["confidence"])
pd.Series(r["probabilities"]).plot.barh(figsize=(7, 3.5), color="#4C72B0"); plt.gca().invert_yaxis(); plt.title("Class probabilities")
savefig("15_predict_example.png")
print("Short text ->", nc.predict("Stock markets fell today.")["warning"])
''')

md("## 2. Build the catalog (fresh database)")
code(r'''
if os.path.exists(nc.DB_PATH):
    os.remove(nc.DB_PATH)

test = pd.read_csv(os.path.join(BASE, "data", "processed", "test.csv"))
n1 = nc.add_articles(test[["title", "text"]].assign(true_label=test["label"]), source="MN-DS (test set)")

news = pd.read_csv(os.path.join(BASE, "data", "processed", "news_article_clean.csv"))
n2 = nc.add_articles(news[["title", "text"]], source="news_article.csv")

n3 = nc.add_articles(pd.DataFrame({"title": ["World Cup final"], "text": [article]}), source="User Upload")
n4 = nc.add_articles(pd.DataFrame({"title": ["World Cup final"], "text": [article]}), source="User Upload")  # duplicate -> skipped
print(f"Inserted: MN-DS test={n1}, news_article={n2}, upload={n3}, duplicate upload={n4} (should be 0)")
''')

md("## 3. Query the catalog")
code(r'''
print("Sports articles:")
display(nc.query(category="Sports", limit=5)[["id", "title", "source", "confidence"]])
print("Keyword 'vaccine':")
display(nc.query(keyword="vaccine", limit=5)[["id", "title", "category", "confidence"]])
print("Uncertain articles from news_article.csv:")
nc.query(category="Uncertain", source="news_article.csv", limit=5)[["id", "title", "confidence"]]
''')

md("## 4. Catalog statistics")
code(r'''
s = nc.stats()
print("Total articles in catalog:", s["total"])
display(s["by_source"])
print("Accuracy where the true label is known:")
display(s["accuracy_by_source"])

with nc.connect() as con:
    ct = pd.read_sql_query("SELECT source, category, COUNT(*) n FROM articles GROUP BY source, category", con)
pv = ct.pivot(index="category", columns="source", values="n").fillna(0)
pv.plot.barh(figsize=(10, 5)); plt.title("Catalog: articles per category and source"); plt.xlabel("articles")
savefig("16_catalog_distribution.png")
''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "04_catalog.ipynb")
print("written 04_catalog.ipynb")
