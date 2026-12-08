"""Generates 03_neural_models.ipynb. Run: python build_nb03.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 3: Neural Models (trained from scratch)
- **TextCNN** (Kim, 2014) and **BiLSTM**, both with an embedding layer learned from our own data (no pre-trained weights)
- Input-length experiment (how many words of the article the model reads)
- Comparison with the classical models from Notebook 2

CPU pe chalta hai (GPU optional).
""")

code(r'''
import os, re, time, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
SEED = 42
keras.utils.set_random_seed(SEED)
sns.set_theme(style="whitegrid")
BASE = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
PROC, FIG = os.path.join(BASE, "data", "processed"), os.path.join(BASE, "results", "figures")
MODELS = os.path.join(BASE, "models")
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=120); plt.show(); plt.close()

CLASSES = ["Politics", "Sports", "Technology", "Business", "Education", "Entertainment", "Health", "Other"]
c2i = {c: i for i, c in enumerate(CLASSES)}
train = pd.read_csv(os.path.join(PROC, "train.csv"))
val   = pd.read_csv(os.path.join(PROC, "val.csv"))
test  = pd.read_csv(os.path.join(PROC, "test.csv"))

def prep(df):   # light cleaning only: stopwords are kept, the network needs context
    t = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.lower()
    return t.str.replace(r"[^a-z0-9' ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).values
Xtr_txt, Xva_txt, Xte_txt = prep(train), prep(val), prep(test)
y_tr, y_va, y_te = (train["label"].map(c2i).values, val["label"].map(c2i).values, test["label"].map(c2i).values)

cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
CLASS_WEIGHT = dict(enumerate(cw))
print("TF", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Class weights:", {CLASSES[k]: round(v, 2) for k, v in CLASS_WEIGHT.items()})
''')

md("## 1. Tokenization (vocabulary learned from the training set only)")
code(r'''
VOCAB = 30000
def make_vectorizer(max_len):
    v = layers.TextVectorization(max_tokens=VOCAB, output_mode="int", output_sequence_length=max_len, standardize=None)
    v.adapt(Xtr_txt)
    return v
''')

md("## 2. Model architectures")
code(r'''
EMB = 128
def build_textcnn(max_len):
    inp = keras.Input(shape=(max_len,), dtype="int64")
    x = layers.Embedding(VOCAB, EMB)(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    pools = [layers.GlobalMaxPooling1D()(layers.Conv1D(128, k, activation="relu")(x)) for k in (3, 4, 5)]
    x = layers.Concatenate()(pools)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name="TextCNN")

def build_bilstm(max_len):
    inp = keras.Input(shape=(max_len,), dtype="int64")
    x = layers.Embedding(VOCAB, EMB, mask_zero=True)(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name="BiLSTM")

build_textcnn(400).summary()
build_bilstm(400).summary()
''')

md("## 3. Training helper")
code(r'''
histories, runs = {}, []

def train_model(builder, max_len, name, epochs=15, batch=32):
    vec = make_vectorizer(max_len)
    Xtr, Xva, Xte = vec(Xtr_txt), vec(Xva_txt), vec(Xte_txt)
    keras.utils.set_random_seed(SEED)
    model = builder(max_len)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    t0 = time.time()
    h = model.fit(Xtr, y_tr, validation_data=(Xva, y_va), epochs=epochs, batch_size=batch,
                  class_weight=CLASS_WEIGHT, callbacks=[es], verbose=2)
    fit_t = time.time() - t0
    pva = model.predict(Xva, verbose=0).argmax(1)
    t0 = time.time(); pte_prob = model.predict(Xte, verbose=0); pred_t = time.time() - t0
    pte = pte_prob.argmax(1)
    run = {"model": name, "max_len": max_len, "epochs_run": len(h.history["loss"]),
           "val_macroF1": f1_score(y_va, pva, average="macro"),
           "test_acc": accuracy_score(y_te, pte), "test_macroF1": f1_score(y_te, pte, average="macro"),
           "train_sec": round(fit_t, 1), "articles_per_sec": int(len(y_te) / max(pred_t, 1e-6))}
    runs.append(run); histories[f"{name}-{max_len}"] = h.history
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in run.items()})
    return model, vec, pte
''')

md("## 4. Experiment: input length (TextCNN reads first 200 / 400 / 800 tokens)")
code(r'''
trained = {}
for L in (200, 400, 800):
    trained[("TextCNN", L)] = train_model(build_textcnn, L, "TextCNN")
''')

md("## 5. BiLSTM (400 tokens)")
code(r'''
trained[("BiLSTM", 400)] = train_model(build_bilstm, 400, "BiLSTM", epochs=10, batch=64)
''')

md("## 6. Training curves")
code(r'''
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for k, h in histories.items():
    axes[0].plot(h["val_loss"], label=k); axes[1].plot(h["val_accuracy"], label=k)
axes[0].set_title("Validation loss"); axes[1].set_title("Validation accuracy")
for a in axes: a.set_xlabel("epoch"); a.legend()
savefig("12_neural_training_curves.png")
''')

md("## 7. Results and comparison with classical models")
code(r'''
neural = pd.DataFrame(runs).round(4)
neural.to_csv(os.path.join(BASE, "results", "neural_results.csv"), index=False)
classical = pd.read_csv(os.path.join(BASE, "results", "classical_test_comparison.csv"))
allm = pd.concat([
    classical[["model", "test_acc", "test_macroF1", "train_sec", "articles_per_sec"]].assign(family="classical"),
    neural.assign(model=neural["model"] + " (" + neural["max_len"].astype(str) + ")")[["model", "test_acc", "test_macroF1", "train_sec", "articles_per_sec"]].assign(family="neural"),
]).sort_values("test_macroF1", ascending=False).reset_index(drop=True)
allm.to_csv(os.path.join(BASE, "results", "all_models_comparison.csv"), index=False)

plt.figure(figsize=(11, 5))
sns.barplot(data=allm, y="model", x="test_macroF1", hue="family", dodge=False)
plt.xlim(0.5, 0.9); plt.title("All models: test macro-F1")
for i, v in enumerate(allm["test_macroF1"]): plt.text(v, i, f" {v:.3f}", va="center")
savefig("13_all_models_comparison.png")
allm
''')

code(r'''
best_key = max((k for k in trained), key=lambda k: f1_score(y_va, trained[k][0].predict(trained[k][1](Xva_txt), verbose=0).argmax(1), average="macro"))
model, vec, pte = trained[best_key]
print("Best neural model (by validation):", best_key)
print(classification_report(y_te, pte, target_names=CLASSES, digits=3))
cm = confusion_matrix(y_te, pte, normalize="true")
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
plt.title(f"{best_key[0]} ({best_key[1]} tokens) confusion matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
savefig("14_confusion_matrix_neural.png")
''')

md("## 8. Save best neural model")
code(r'''
end2end = keras.Sequential([keras.Input(shape=(1,), dtype="string"), vec, model])
end2end.save(os.path.join(MODELS, f"best_neural_{best_key[0]}_{best_key[1]}.keras"))
json.dump({"classes": CLASSES, "model": best_key[0], "max_len": best_key[1]}, open(os.path.join(MODELS, "best_neural_meta.json"), "w"))
print(os.listdir(MODELS))
''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "03_neural_models.ipynb")
print("written 03_neural_models.ipynb")
