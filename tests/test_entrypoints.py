import gzip
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.ltm.dataio import load_npz_batches

ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def test_all_sources_compile_even_without_optional_dependencies(self):
        for path in (ROOT / "src" / "ltm").glob("*.py"):
            with self.subTest(path=path):
                compile(path.read_bytes(), str(path), "exec")
        notebook = ROOT / "notebooks" / "Sanity_Check.ipynb"
        for index, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{notebook} cell {index}", "exec")

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "needs full environment")
    def test_embedding_limits_across_files(self):
        from src.ltm import embeddings

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for batch in ("a", "b", "c"):
                with gzip.open(root / f"{batch}.jsonl.gz", "wt", encoding="utf-8") as out:
                    for i in range(3):
                        print(json.dumps({"doc_id": f"{batch}{i}", "full_text": ["law"]}), file=out)
            args = [
                "embeddings", "--batches-dir", directory, "--out-dir", directory,
                "--max-docs", "2", "--max-total-docs", "3", "--device", "cpu",
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(embeddings.AutoTokenizer, "from_pretrained"),
                patch.object(embeddings.AutoModel, "from_pretrained"),
                patch.object(embeddings, "embed_document", return_value=np.ones(4)),
            ):
                embeddings.main()
            X, ids, _, files = load_npz_batches(root)
            self.assertEqual(ids.tolist(), ["a0", "a1", "b0"])
            self.assertEqual(X.shape, (3, 4))
            self.assertEqual(len(files), 2)
