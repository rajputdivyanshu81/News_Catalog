"""Retrain the classifier used by the app.

    .venv\\Scripts\\python src\\train.py            # train, evaluate on the test set, save if better
    .venv\\Scripts\\python src\\train.py --force    # save even if not better
    .venv\\Scripts\\python src\\train.py --rebuild  # also re-classify every article in the catalog

Recipe (chosen by 5-fold cross-validation on train+val, see README):
  * headline repeated TITLE_WEIGHT times in front of the body, so it counts more
  * TF-IDF on word 1-2 grams (lemmatised, stop words removed), 50k features
  * Linear SVM, calibrated with 5-fold CV so the app gets real probabilities
  * trained on train + val; the test set is only used for the final score
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newscatalog as nc  # noqa: E402

TITLE_WEIGHT = 4
C = 3.0
PROC = os.path.join(nc.BASE, "data", "processed")
INDIAN = os.path.join(nc.BASE, "data", "raw", "indian_news.csv")  # made by src/collect_indian.py
RAW = os.path.join(nc.BASE, "data", "raw")
# extra Indian sources: name -> (file, default weight, separate test file or None). Weight 0 = off (Inshorts and TOI lowered accuracy).
EXTRA = {
    "abp": (os.path.join(RAW, "indian_abp_train_fixed.csv"), 0.3, os.path.join(RAW, "indian_abp_test_fixed.csv")),  # src/fix_labels.py
    "fin": (os.path.join(RAW, "indian_fin.csv"), 0.3, None),                                                       # src/prepare_toi.py
    "ins": (os.path.join(RAW, "indian_inshorts_fixed.csv"), 0.0, None),                                           # src/fix_labels.py
    "toi": (os.path.join(RAW, "indian_toi.csv"), 0.0, None),                                                       # src/prepare_toi.py
}


def split_indian():
    """Indian articles: a fixed 25% (chosen by URL hash, so it never changes as the set grows) is kept for testing."""
    if not os.path.exists(INDIAN):
        return None, None
    ind = pd.read_csv(INDIAN).dropna(subset=["text", "label"])
    ind["title"] = ind["title"].fillna("")
    held = ind["url"].map(lambda u: int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 4 == 0)
    return ind[~held].reset_index(drop=True), ind[held].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="save even if test accuracy does not improve")
    ap.add_argument("--w", nargs="*", default=[], help="source weights, e.g. --w abp=0.3 ins=0.1 toi=0 (0 = not used)")
    ap.add_argument("--rebuild", action="store_true", help="re-classify the whole catalog with the saved model")
    args = ap.parse_args()

    if nc._lemma is None:
        sys.exit("WordNet is not available; run: .venv\\Scripts\\python -m nltk.downloader wordnet omw-1.4")

    train = pd.concat([pd.read_csv(os.path.join(PROC, f)) for f in ("train.csv", "val.csv")], ignore_index=True)
    test = pd.read_csv(os.path.join(PROC, "test.csv"))
    train["w"] = 1.0
    ind_train, ind_test = split_indian()
    if ind_train is not None:
        ind_test.to_csv(os.path.join(PROC, "test_indian.csv"), index=False)
        train = pd.concat([train, ind_train[["title", "text", "label"]].assign(w=1.0)], ignore_index=True)
        print(f"Indian news: {len(ind_train)} articles added to training, {len(ind_test)} held out for testing.")
    weights = {k: v[1] for k, v in EXTRA.items()}
    weights.update({a.split("=")[0]: float(a.split("=")[1]) for a in args.w})
    extra_tests = {}
    for name, (path, _, test_path) in EXTRA.items():
        if weights[name] <= 0 or not os.path.exists(path):
            continue
        d = pd.read_csv(path).dropna(subset=["title", "label"])
        d["text"] = d["text"].fillna("")
        if test_path and os.path.exists(test_path):
            extra_tests[name] = pd.read_csv(test_path).dropna(subset=["text", "label"]).assign(title=lambda x: x["title"].fillna(""))
        else:  # hold out ~3% by hash of the url (stable as the file grows)
            held = d["url"].map(lambda u: int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 33 == 0)
            extra_tests[name], d = d[held].reset_index(drop=True), d[~held]
        train = pd.concat([train, d[["title", "text", "label"]].assign(w=weights[name])], ignore_index=True)
        print(f"{name}: {len(d)} articles added to training (weight {weights[name]}), {len(extra_tests[name])} held out.")

    def docs(df):
        return [nc.preprocess(nc.compose(t, x, TITLE_WEIGHT)) for t, x in zip(df["title"].fillna(""), df["text"].fillna(""))]

    print(f"Training on {len(train)} articles (train + val)...")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform(docs(train))
    clf = CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=5).fit(X, train["label"], sample_weight=train["w"].values)

    pred = clf.predict(vec.transform(docs(test)))
    acc, f1 = accuracy_score(test["label"], pred), f1_score(test["label"], pred, average="macro")
    print(f"\nTest set ({len(test)} articles): accuracy {acc:.3f}, macro-F1 {f1:.3f}\n")
    print(classification_report(test["label"], pred, digits=3))

    old = nc.load_model()

    def old_acc_on(df):
        p = old["model"].predict(old["vectorizer"].transform(
            [nc.preprocess(nc.compose(t, x, old.get("title_weight", 1))) for t, x in zip(df["title"].fillna(""), df["text"].fillna(""))]))
        return accuracy_score(df["label"], p)

    old_acc = old_acc_on(test)
    print(f"Current saved model on the MN-DS test set: {old_acc:.3f}")
    better = acc > old_acc
    if ind_test is not None and len(ind_test):
        new_ind = accuracy_score(ind_test["label"], clf.predict(vec.transform(docs(ind_test))))
        old_ind = old_acc_on(ind_test)
        print(f"Indian test set ({len(ind_test)} articles): new model {new_ind:.3f}, current saved model {old_ind:.3f}")
        print(classification_report(ind_test["label"], clf.predict(vec.transform(docs(ind_test))), digits=3))
        better = new_ind > old_ind and acc >= old_acc - 0.03   # must help on Indian news without hurting MN-DS by more than 3 points

    for name, df in extra_tests.items():
        print(f"{name} test set ({len(df)} articles): new model {accuracy_score(df['label'], clf.predict(vec.transform(docs(df)))):.3f}, "
              f"current saved model {old_acc_on(df):.3f}")

    if not better and not args.force:
        print("New model is not better; nothing saved (use --force to save anyway).")
    else:
        if os.path.exists(nc.MODEL_PATH):
            backup = nc.MODEL_PATH.replace(".joblib", f".backup-{datetime.now():%Y%m%d-%H%M%S}.joblib")
            shutil.copy2(nc.MODEL_PATH, backup)
            print(f"Previous model backed up to {os.path.relpath(backup, nc.BASE)}")
        bundle = {
            "name": "Linear SVM", "vectorizer": vec, "model": clf, "classes": list(clf.classes_),
            "use_lemma": True, "title_weight": TITLE_WEIGHT,
            "metrics": {"test_accuracy": round(acc, 4), "test_macro_f1": round(f1, 4), "test_size": len(test),
                        "train_size": len(train), "trained_at": datetime.now().isoformat(timespec="seconds")},
        }
        joblib.dump(bundle, nc.MODEL_PATH)
        with open(os.path.join(nc.BASE, "models", "best_classical_meta.json"), "w") as f:
            json.dump({k: v for k, v in bundle.items() if k in ("name", "classes", "title_weight", "metrics")}, f, indent=2)
        print(f"Saved new model to {os.path.relpath(nc.MODEL_PATH, nc.BASE)}")
        nc.reset_model()

    if args.rebuild:
        n = nc.reclassify_all()
        print(f"Re-classified {n} catalog articles with the saved model.")


if __name__ == "__main__":
    main()
