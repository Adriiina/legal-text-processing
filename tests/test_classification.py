import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.ltm import classify_baselines, prepare_domaincls, prepare_timecls


def run_cli(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.split = self.root / "split"
        self.train = self.split / "train.csv"
        self.valid = self.split / "valid.csv"
        self.args = ["--batches-dir", self.root, "--out-dir", self.split]
        with gzip.open(self.root / "batch.jsonl.gz", "wt", encoding="utf-8") as batch:
            for i in range(8):
                row = {
                    "doc_id": f"{i:03}",
                    "rights_year": 1991 if i < 4 else 2012,
                    "full_text": ["court", "patent" if i < 4 else "lease"],
                }
                batch.write(json.dumps(row) + "\n")

    def test_time_split_and_baselines(self):
        run_cli(prepare_timecls, *self.args, "--min-docs-per-class", 4)
        train, valid = pd.read_csv(self.train), pd.read_csv(self.valid)
        self.assertEqual(train.label.value_counts().to_dict(), {"1990s": 3, "2010s": 3})
        self.assertEqual(valid.label.value_counts().to_dict(), {"1990s": 1, "2010s": 1})
        self.assertTrue(set(train.doc_id).isdisjoint(valid.doc_id))

        out = self.root / "baselines"
        run_cli(classify_baselines, "--train-csv", self.train, "--valid-csv", self.valid,
                "--out-dir", out, "--mlp-max-iter", 300)
        self.assertTrue((out / "tfidf_vectorizer.joblib").is_file())
        for model in ("lr", "mlp"):
            metrics = json.loads((out / f"{model}_metrics.json").read_text())
            self.assertEqual(metrics["labels"], ["1990s", "2010s"])
            matrix = np.loadtxt(out / f"{model}_confusion_matrix.csv", delimiter=",")
            np.testing.assert_array_equal(matrix.sum(axis=1), [1, 1])

    def test_external_labels_preserve_ids_and_drop_singletons(self):
        labels_csv = self.root / "labels.csv"
        labels = ["01", "01", "1", "1", "NA", "NA", "rare"]
        pd.DataFrame({
            "doc_id": [f"{i:03}" for i in range(len(labels))], "label": labels,
        }).to_csv(labels_csv, index=False)
        run_cli(prepare_domaincls, *self.args, "--labels-csv", labels_csv,
                "--min-docs-per-class", 1)
        _, train, _, valid, retained = classify_baselines.load_split(self.train, self.valid)
        self.assertEqual(retained, ["01", "1", "NA"])
        self.assertCountEqual(train, retained)
        self.assertCountEqual(valid, retained)

    def test_invalid_splits_do_not_write_empty_files(self):
        with self.assertRaisesRegex(SystemExit, "two classes"):
            run_cli(prepare_timecls, *self.args, "--min-docs-per-class", 5)
        for ratio in (0, 1):
            with self.assertRaisesRegex(SystemExit, "val-ratio"):
                run_cli(prepare_timecls, *self.args, "--val-ratio", ratio)
        self.assertFalse(self.train.exists())
        self.assertFalse(self.valid.exists())

    def test_unknown_validation_label_is_rejected(self):
        run_cli(prepare_timecls, *self.args, "--min-docs-per-class", 4)
        self.valid.write_text("text,label\ncourt,1980s\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "absent"):
            classify_baselines.load_split(self.train, self.valid)
