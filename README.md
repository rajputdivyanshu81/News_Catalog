# News Catalog Using NLP

Classifies news articles into Politics, Sports, Technology, Business, Education, Entertainment, Health or Other, and stores them in a searchable catalog.

## Folder structure
```
data/raw/          original datasets (MN-DS, news_article.csv)
data/processed/    cleaned train/val/test splits, news_article_clean.csv, news_article_categorized.csv
notebooks/         01 EDA & cleaning | 02 classical models | 03 neural models | 04 catalog
models/            best_classical.joblib (Linear SVM), nb_scratch.joblib, best_neural_TextCNN_800.keras
catalog/news.db    SQLite catalog
results/           metrics CSVs and figures/ (all graphs)
src/newscatalog.py preprocessing, predict(), catalog functions
app.py             Gradio web app
```

## Run the web app
```powershell
.venv\Scripts\python app.py
```
Then open http://127.0.0.1:7860

To let other people open it, set one of these before running:
`$env:NEWSCATALOG_HOST='0.0.0.0'` (devices on the same network) or `$env:NEWSCATALOG_SHARE='1'` (temporary public link).
`NEWSCATALOG_PORT` changes the port.

## Re-run a notebook
```powershell
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\04_catalog.ipynb
```
Notebooks 1–3 were run with the system Python (needs: pandas, scikit-learn, nltk, ftfy, wordcloud, seaborn, tensorflow).

## Results (MN-DS test set, 854 articles)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| **Linear SVM, headline x4, train+val (app model, `src/train.py`)** | **85.2%** | **0.857** |
| Linear SVM (TF-IDF, notebook 2) | 83.3% | 0.833 |
| Logistic Regression | 81.3% | 0.816 |
| TextCNN (800 tokens) | 80.7% | 0.810 |
| Naive Bayes (from scratch) | 73.4% | 0.739 |
| BiLSTM (400 tokens) | 74.0% | 0.739 |

The app model repeats the headline 4 times before the body (headlines carry most of the topic signal) and is trained on train + val. Headline weight and C were picked by 5-fold cross-validation on train + val (84.6% CV); the test set was used once, at the end. When the model is under 50% confident the article is marked Uncertain: that holds back 5.6% of test articles and raises accuracy on the rest to 87.7%.

## Retrain the app model
```powershell
.venv\Scripts\python src\train.py --rebuild
```
Trains, scores on the test set, saves only if better (the old model is backed up next to it), and with `--rebuild` re-classifies every article in the catalog.

Dataset: MN-DS (Petukhova & Fachada, 2023, CC-BY 4.0, DOI 10.5281/zenodo.7394850), via the Hugging Face mirror `textminr/mn-ds`.

## Data is not in this repository
The `data/` folder, the 150 MB catalog database and the three `English_*_shc_ldc_lpc.csv` files are left out (GitHub's 100 MB file limit, and the articles belong to their publishers). Re-create them:

1. Put MN-DS (`mnds_train.jsonl`) and `news_article.csv` in `data/raw/` and run the notebooks in `notebooks/` (they write `data/processed/`).
2. Indian news, optional but recommended:
   - `python src/collect_indian.py` collects real articles from newspaper RSS feeds (`data/raw/indian_news.csv`).
   - Download the Indian financial news and Times of India headline datasets (see `src/prepare_toi.py`) and run it.
   - Put the `English_*_shc_ldc_lpc.csv` files in the project folder and run `python src/prepare_abp.py`, then `python src/fix_labels.py`.
3. `python src/train.py --rebuild` trains the model and rebuilds the catalog.

The trained model (`models/best_classical.joblib`) is included, so `python app.py` works without any data (the catalog starts empty).
