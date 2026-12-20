import gzip
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from tqdm import tqdm


def stream_jsonl_gz(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a gzipped batch, skipping malformed records."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            if isinstance(row, dict):
                yield row
            else:
                print(f"Skipping invalid record in {path} at line {number}")


def load_npz_batches(emb_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Path]]:
    """Stack local embedding batches and their aligned document metadata."""
    files = sorted(emb_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {emb_dir}")

    matrices, ids, years = [], [], []
    for path in tqdm(files, desc="Loading embeddings"):
        # Existing embedding batches store optional years and IDs as object arrays.
        with np.load(path, allow_pickle=True) as data:
            X, doc_ids, rights_year = data["X"], data["doc_ids"], data["rights_year"]
        if X.ndim != 2 or doc_ids.shape != (len(X),) or rights_year.shape != (len(X),):
            raise ValueError(f"Embedding and metadata shapes do not match in {path}")
        matrices.append(X.astype(np.float32, copy=False))
        ids.append(doc_ids)
        years.append(rights_year)
    return np.vstack(matrices), np.concatenate(ids), np.concatenate(years), files

