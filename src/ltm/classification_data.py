"""Shared dataset preparation and CSV loading for both classifiers."""

import random

import pandas as pd


def stratified_split(df, min_docs_per_class, val_ratio, seed):
    """Keep at least one training and validation document per retained label."""
    if not 0 < val_ratio < 1:
        raise SystemExit("--val-ratio must be between 0 and 1, exclusive.")
    if min_docs_per_class < 1:
        raise SystemExit("--min-docs-per-class must be positive.")

    df = df.dropna(subset=["text", "label"])
    df = df[(df["text"] != "") & (df["label"] != "")]
    counts = df["label"].value_counts()
    keep = counts[counts >= max(2, min_docs_per_class)].index
    if len(keep) < 2:
        raise SystemExit(
            "Need at least two classes with enough documents for both splits. "
            "Check labels and --min-docs-per-class."
        )

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for _, group in df[df["label"].isin(keep)].groupby("label"):
        idx = list(group.index)
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_ratio))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return df.loc[sorted(train_idx)], df.loc[sorted(val_idx)]


def load_classification_data(train_csv, valid_csv):
    # Labels such as "01" and "NA" must remain distinct strings in both files.
    def read_split(path):
        return pd.read_csv(
            path, usecols=["text", "label"], dtype=str,
            keep_default_na=False, na_values=[""],
        ).dropna()

    train = read_split(train_csv)
    valid = read_split(valid_csv)
    labels = sorted(train["label"].unique().tolist())
    if len(labels) < 2 or valid.empty:
        raise SystemExit("Need at least two training classes and nonempty validation data.")
    if not valid["label"].isin(labels).all():
        raise SystemExit("Validation data contains labels absent from the training set.")
    return train, valid, labels
