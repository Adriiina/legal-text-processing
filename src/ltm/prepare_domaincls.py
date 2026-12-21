import argparse
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
from tqdm import tqdm

from .classification_data import stratified_split
from .dataio import stream_jsonl_gz


def iter_docs(batches_dir: Path):
    for fp in sorted(batches_dir.glob("*.jsonl.gz")):
        for row in stream_jsonl_gz(fp):
            toks = row.get("full_text", [])
            if not isinstance(toks, list) or not toks:
                continue
            yield {
                "doc_id": str(row["doc_id"]) if row.get("doc_id") is not None else None,
                "rights_year": row.get("rights_year"),
                "domain": str(row["domain"]) if row.get("domain") is not None else None,
                "text": " ".join(toks),
            }

def main():
    ap = argparse.ArgumentParser(description="Prepare legal-domain classification dataset")
    ap.add_argument("--batches-dir", required=True, help="data/batches with *.jsonl.gz")
    ap.add_argument("--out-dir", required=True, help="data/processed/domaincls")
    ap.add_argument("--labels-csv", default=None, help="Optional external labels: CSV with doc_id,label")
    ap.add_argument("--min-docs-per-class", type=int, default=50)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=-1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load texts (and maybe embedded domain)
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(tqdm(iter_docs(Path(args.batches_dir)), desc="Scanning")):
        if args.max_docs > 0 and i >= args.max_docs:
            break
        rows.append(row)
    if not rows:
        raise SystemExit("No documents found.")

    df = pd.DataFrame(rows)

    # 2) Merge labels
    if args.labels_csv:
        lab = pd.read_csv(
            args.labels_csv, usecols=["doc_id", "label"], dtype=str,
            keep_default_na=False, na_values=[""],
        ).dropna()
        df = df.merge(lab, on="doc_id", how="left", validate="many_to_one")
    else:
        # Expect 'domain' column in batches
        if df["domain"].isna().all():
            raise SystemExit("No labels-csv provided and no 'domain' in batches. Provide --labels-csv.")
        df["label"] = df["domain"]

    df_train, df_val = stratified_split(
        df, args.min_docs_per_class, args.val_ratio, args.seed
    )

    df_train.to_csv(out_dir / "train.csv", index=False)
    df_val.to_csv(out_dir / "valid.csv", index=False)

    with open(out_dir / "README.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Domain classification dataset\n"
            f"- Classes: {sorted(df_train['label'].unique())}\n"
            f"- Train: {len(df_train)}  Valid: {len(df_val)} (val_ratio={args.val_ratio})\n"
            f"- Dropped classes < {max(2, args.min_docs_per_class)} docs\n"
        )
    print(f"Wrote train/valid to {out_dir.resolve()}")

if __name__ == "__main__":
    main()
