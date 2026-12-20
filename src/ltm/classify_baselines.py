import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from .classification_data import load_classification_data


def load_split(train_csv: Path, valid_csv: Path):
    df_tr, df_va, labels = load_classification_data(train_csv, valid_csv)
    Xtr, ytr = df_tr["text"].tolist(), df_tr["label"].tolist()
    Xva, yva = df_va["text"].tolist(), df_va["label"].tolist()
    return (Xtr, ytr, Xva, yva, labels)

def train_vectorizer(Xtr, max_features=100000, min_df=2, ngram_range=(1,2)):
    vec = TfidfVectorizer(max_features=max_features, min_df=min_df, ngram_range=ngram_range)
    Xtr_t = vec.fit_transform(Xtr)
    return vec, Xtr_t

def evaluate(model, Xva_t, yva, labels, out_dir: Path, tag: str):
    yp = model.predict(Xva_t)
    acc = accuracy_score(yva, yp)
    f1m = f1_score(yva, yp, labels=labels, average="macro", zero_division=0)
    report = classification_report(yva, yp, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(yva, yp, labels=labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc, "macro_f1": f1m, "labels": labels, "report": report}, f, indent=2)
    np.savetxt(out_dir / f"{tag}_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    print(f"[{tag}] acc={acc:.4f}  macroF1={f1m:.4f}")

def main():
    ap = argparse.ArgumentParser(description="Text classification baselines (TF-IDF -> LR/MLP)")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--valid-csv", required=True)
    ap.add_argument("--out-dir", required=True, help="models/timecls_baselines")
    ap.add_argument("--max-features", type=int, default=100000)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--ngram", type=int, nargs=2, default=(1,2))
    ap.add_argument("--mlp-max-iter", type=int, default=20, help="Maximum training epochs for the MLP")
    args = ap.parse_args()

    Xtr, ytr, Xva, yva, labels = load_split(Path(args.train_csv), Path(args.valid_csv))
    print(f"Labels: {labels}  | train={len(ytr)}  valid={len(yva)}")

    vec, Xtr_t = train_vectorizer(Xtr, max_features=args.max_features, min_df=args.min_df, ngram_range=tuple(args.ngram))
    Xva_t = vec.transform(Xva)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, out_dir / "tfidf_vectorizer.joblib")

    lr = LogisticRegression(solver="saga", max_iter=2000, random_state=42)
    # scikit-learn 1.10 introduced alpha = 1/C.
    if "alpha" in lr.get_params():
        lr.set_params(alpha=0.5)
    else:
        lr.set_params(C=2.0)
    lr.fit(Xtr_t, ytr)
    evaluate(lr, Xva_t, yva, labels, out_dir, tag="lr")

    # MLP (simple)
    mlp = MLPClassifier(
        hidden_layer_sizes=(512,), activation="relu", batch_size=min(256, len(ytr)),
        max_iter=args.mlp_max_iter, random_state=42,
    )
    mlp.fit(Xtr_t, ytr)
    evaluate(mlp, Xva_t, yva, labels, out_dir, tag="mlp")

if __name__ == "__main__":
    main()
