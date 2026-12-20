import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.ltm import bertopic_gloss, lda_gloss, topic_bertopic, topic_lda
from src.ltm.topic_timelines import yearly_means


class TopicTests(unittest.TestCase):
    def test_bertopic_matches_text_to_embeddings_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with gzip.open(root / "one.jsonl.gz", "wt", encoding="utf-8") as batch:
                print("null\ninvalid json", file=batch)
                for doc_id, word in [(7, "lease"), (8, "court")]:
                    print(json.dumps(dict(doc_id=doc_id, full_text=[word])), file=batch)
            docs = topic_bertopic.build_doc_texts_for_ids(np.array(["8", "7"]), root)
            self.assertEqual(docs, ["court", "lease"])
            for invalid in (["7", "7"], ["7", "9"]):
                with self.assertRaisesRegex(ValueError, "doc_id"):
                    topic_bertopic.build_doc_texts_for_ids(np.array(invalid), root)

    @patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "2"})
    def test_lda_limit_and_gloss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with gzip.open(root / "first.jsonl.gz", "wt", encoding="utf-8") as batch:
                for i, tokens in enumerate([[], ["NA", "001"], ['court, "law"'], ["excluded"]]):
                    row = {"doc_id": i, "rights_year": 2000 + i, "full_text": tokens}
                    print(json.dumps(row), file=batch)
            # Neither vocabulary building nor vectorization should open this batch.
            (root / "second.jsonl.gz").write_bytes(b"invalid gzip")
            with patch.object(sys, "argv", [
                "topic_lda", "--batches-dir", directory, "--out-dir", directory,
                "--n-topics", "2", "--max-docs", "2", "--min-freq", "1",
            ]):
                topic_lda.main()
            docs = pd.read_csv(root / "lda_doc_topics_k2.csv")
            self.assertEqual(docs["doc_id"].tolist(), [1, 2])
            with np.load(root / "lda_doc_topic_k2.npz") as result:
                np.testing.assert_allclose(result["doc_topic"].sum(axis=1), 1, atol=1e-6)

            with patch.object(sys, "argv", [
                "lda_gloss", "--topics-csv", str(root / "lda_topics_k2.csv"),
                "--timelines-csv", str(root / "lda_timelines_k2.csv"),
                "--out-csv", str(root / "gloss.csv"),
            ]):
                lda_gloss.main()
            gloss = pd.read_csv(root / "gloss.csv")
            self.assertEqual(gloss["topic_id"].tolist(), [0, 1])
            self.assertAlmostEqual(gloss["mean_prevalence"].sum(), 1.0, places=5)
            for words in gloss["top_words"]:
                for word in ["001", "NA", 'court, "law"']:
                    self.assertIn(word, words)
                self.assertNotIn("excluded", words)

    def test_bertopic_confidence_is_not_a_topic_distribution(self):
        topics = [1, -1, 0, 1]
        years = [2001, "2001", 2000, None]
        for confidence in (None, np.array([0.9, 0, 0.8, 0.9])):
            scores = topic_bertopic.topic_scores(topics, confidence)
            yearly = yearly_means(scores, years)
            self.assertEqual(yearly.columns.tolist(), ["rights_year", 0, 1])
            self.assertEqual(yearly["rights_year"].tolist(), [2000, 2001])
            np.testing.assert_allclose(yearly[[0, 1]], [[1, 0], [0, 0.5]])

    def test_bertopic_per_topic_probabilities(self):
        probs = np.array([[0.3, 0.7], [0.1, 0.9]])
        scores = topic_bertopic.topic_scores([1, 1], probs)
        yearly = yearly_means(scores, [2000, 2000])
        np.testing.assert_allclose(yearly[[0, 1]], [[0.2, 0.8]])

    def test_bertopic_gloss_without_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({
                "Topic": [0],
                "Representation": [["due process", "law, civil", "tax"]],
            }).to_csv(root / "topics.csv", index=False)
            (root / "years.csv").write_text("rights_year,0\n", encoding="utf-8")
            with patch.object(sys, "argv", [
                "bertopic_gloss", "--topics-csv", str(root / "topics.csv"),
                "--timelines-csv", str(root / "years.csv"),
                "--out-csv", str(root / "gloss.csv"), "--top-n", "2",
            ]):
                bertopic_gloss.main()
            gloss = pd.read_csv(root / "gloss.csv")
            self.assertEqual(gloss.loc[0, "top_words"], "due process, law, civil")
            self.assertTrue(pd.isna(gloss.loc[0, "peak_year"]))
