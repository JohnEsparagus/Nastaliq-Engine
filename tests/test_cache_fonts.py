import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src.cache import load_index
from src.cache_fonts import assign_fonts
from src.dataset import LineDataset, pad_collate
from src.train import split_rows, VAL_SOURCE


class TestMixedCache(unittest.TestCase):
    def test_assignment_balanced_reproducible_and_preserves_ids(self):
        indices = list(range(101))
        jobs = assign_fonts(indices, 7, 42)
        self.assertEqual(jobs, assign_fonts(indices, 7, 42))
        self.assertNotEqual(jobs, assign_fonts(indices, 7, 43))
        self.assertEqual([i for i, _ in jobs], indices)
        counts = [sum(font == f for _, font in jobs) for f in range(7)]
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_portable_cache_keeps_split_and_loads_training_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            corpus = folder / "corpus.tsv"
            corpus.write_text(f"training\ta\n{VAL_SOURCE}\tb\n", encoding="utf-8")
            (folder / "index.tsv").write_text("0\t40\ta\n1\t48\tb\n", encoding="utf-8")
            (folder / "metadata.json").write_text(json.dumps({
                "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest()
            }), encoding="utf-8")
            Image.new("L", (40, 64), 255).save(folder / "000000.png")
            Image.new("L", (48, 64), 255).save(folder / "000001.png")
            with patch("src.cache.CORPUS", corpus), patch("src.train.CORPUS", corpus):
                training, validation = split_rows(cache=folder)
                self.assertEqual([r[0] for r in training], [0])
                self.assertEqual([r[0] for r in validation], [1])
                with patch("src.dataset.load_chars", return_value=["a", "b"]):
                    ds = LineDataset(training + validation, cache=folder)
                    images, targets, lengths, _ = pad_collate([ds[0], ds[1]])
                    self.assertEqual(tuple(images.shape), (2, 1, 64, 48))
                    self.assertEqual(targets.tolist(), [1, 2])
                    self.assertEqual(lengths.tolist(), [10, 12])
                corpus.write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "different corpus"):
                    load_index(folder)


if __name__ == "__main__":
    unittest.main()
