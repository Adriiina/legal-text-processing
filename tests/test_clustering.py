import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.ltm import clustering, kmeans_report


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cluster_exports_preserve_centers_and_document_order(self):
        points = np.array([[1, 2], [2, 2], [9, 8], [9, 9]], dtype=np.float32)
        for name, X, ids, years in (
            ("b", points[2:], ["c", "d"], [2020, 2021]),
            ("a", points[:2], ["a,1", "b"], [None, 2001]),
        ):
            np.savez(self.root / f"{name}.npz", X=X, doc_ids=ids, rights_year=years)
        out = self.root / "clusters"
        with patch.object(sys, "argv", [
            "clustering", "--emb-dir", str(self.root), "--out-dir", str(out), "--k", "2"
        ]):
            clustering.main()

        with (out / "kmeans_k2_labels.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["doc_id"] for row in rows], ["a,1", "b", "c", "d"])
        self.assertEqual(rows[0]["rights_year"], "")
        labels = np.array([int(row["cluster"]) for row in rows])
        with np.load(out / "kmeans_k2_centers.npz") as data:
            centers = data["centers"]
        self.assertEqual(centers.shape, (2, 2))
        for label, center in enumerate(centers):
            np.testing.assert_allclose(center, points[labels == label].mean(axis=0))

    def test_inconsistent_batch_fails_before_clustering(self):
        np.savez(self.root / "bad.npz", X=np.zeros((2, 3)), doc_ids=["a"], rights_year=[1990])
        with self.assertRaisesRegex(ValueError, "bad.npz"):
            clustering.load_npz_batches(self.root)

    def test_recommendation_is_a_tested_candidate(self):
        for k, inertia, silhouette in [(2, 100, 0.4), (6, 60, 0.8)]:
            record = dict(k=k, inertia=inertia, silhouette=silhouette, n_docs=30)
            (self.root / f"kmeans_k{k}_metrics.json").write_text(json.dumps(record))
        with patch.object(sys, "argv", ["kmeans_report", "--kmeans-dir", str(self.root)]):
            kmeans_report.main()
        rec = json.loads((self.root / "kmeans_recommendation.json").read_text())
        self.assertIn(rec["k_compromise"], (2, 6))
        self.assertEqual(rec["k_best_silhouette"], 6)
        for metric in ("elbow", "silhouette"):
            self.assertGreater((self.root / f"kmeans_{metric}.png").stat().st_size, 0)
