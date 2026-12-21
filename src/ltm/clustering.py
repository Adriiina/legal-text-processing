import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .dataio import load_npz_batches


def run_kmeans(
    X: np.ndarray,
    k: int,
    init: str = "k-means++",
    max_iter: int = 300,
    n_init: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    km = KMeans(
        n_clusters=k,
        init=init,
        max_iter=max_iter,
        n_init=n_init,
        random_state=random_state,
        verbose=0,
    )
    labels = km.fit_predict(X)
    inertia = float(km.inertia_)
    # Silhouette is expensive; compute on a subset if N is huge
    sample = slice(None, None, X.shape[0] // 20000 if X.shape[0] > 50000 else 1)
    sil = None
    if 1 < np.unique(labels[sample]).size < len(labels[sample]):
        sil = float(silhouette_score(X[sample], labels[sample]))

    return {
        "labels": labels.astype(np.int32),
        "inertia": inertia,
        "silhouette": sil,
        "centers": km.cluster_centers_.astype(np.float32),
    }


def save_outputs(
    out_dir: Path,
    k: int,
    doc_ids: np.ndarray,
    years: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    inertia: float,
    silhouette: float | None,
    files_loaded: List[Path],
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Labels table (CSV)
    labels_csv = out_dir / f"kmeans_k{k}_labels.csv"
    with open(labels_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "rights_year", "cluster"])
        writer.writerows(zip(doc_ids, years, labels, strict=True))

    # Metrics JSON
    metrics_json = out_dir / f"kmeans_k{k}_metrics.json"
    meta = {
        "k": k,
        "inertia": inertia,
        "silhouette": silhouette,
        "n_docs": int(doc_ids.shape[0]),
        "sources": [str(p.name) for p in files_loaded],
    }
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    centers_npz = out_dir / f"kmeans_k{k}_centers.npz"
    np.savez_compressed(centers_npz, k=k, centers=centers)

    # Small README for this run
    readme = out_dir / f"kmeans_k{k}_README.txt"
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            f"KMeans results (k={k})\n"
            f"- Docs: {doc_ids.shape[0]}\n"
            f"- Inertia: {inertia:.2f}\n"
            f"- Silhouette: {silhouette if silhouette is not None else 'n/a'}\n"
            f"- Labels CSV: {labels_csv.name}\n"
            f"- Centers: {centers_npz.name}\n"
            f"- Metrics JSON: {metrics_json.name}\n"
        )


def main():
    ap = argparse.ArgumentParser(description="Cluster BERT embeddings with KMeans")
    ap.add_argument("--emb-dir", type=str, required=True, help="Directory with *.npz from embeddings.py")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for labels/metrics")
    ap.add_argument("--k", type=int, nargs="+", required=True, help="One or more K values, e.g., --k 50 75 100")
    ap.add_argument("--init", type=str, default="k-means++")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--n-init", type=int, default=10)
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args()

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)

    X, doc_ids, years, files_loaded = load_npz_batches(emb_dir)

    for k in args.k:
        print(f"\n== KMeans: k={k} ==")
        res = run_kmeans(
            X=X,
            k=k,
            init=args.init,
            max_iter=args.max_iter,
            n_init=args.n_init,
            random_state=args.random_state,
        )
        save_outputs(
            out_dir=out_dir,
            k=k,
            doc_ids=doc_ids,
            years=years,
            labels=res["labels"],
            centers=res["centers"],
            inertia=res["inertia"],
            silhouette=res["silhouette"],
            files_loaded=files_loaded,
        )
        print(f"Saved labels/metrics for k={k} to {out_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
