import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_only import GRADES, balanced_training, evaluate, load_patients, split_patients


class ImageWorkflowTests(unittest.TestCase):
    def test_split_keeps_patients_together(self):
        patients = {i: {"grade": i // 6 + 1, "paths": ["left", "right"]}
                    for i in range(30)}
        splits = split_patients(patients)
        self.assertEqual(splits, split_patients(patients))
        groups = [set(ids) for ids in splits.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(set.union(*groups), set(patients))
        for ids in splits.values():
            self.assertEqual({patients[i]["grade"] for i in ids}, set(GRADES))

    def test_balancing_uses_only_supplied_training_ids(self):
        patients = {i: {"grade": i // 4 + 1} for i in range(20)}
        train = list(range(19))
        seen = []

        def fake_features(patients, ids, extractor, cache, tag, **kwargs):
            seen.extend(ids)
            return np.array([[i, i] for i in ids], dtype=float)

        with patch("image_only.cached_features", side_effect=fake_features):
            x, y, counts = balanced_training(
                patients, train, np.array([[i, i] for i in train], dtype=float), None, None)
        self.assertTrue(set(seen) <= set(train))
        self.assertEqual(len(x), len(y))
        self.assertEqual({int((y == g).sum()) for g in GRADES}, {max(counts.values())})

    def test_class_metrics(self):
        labels = np.array(GRADES)
        summary, rows, matrix = evaluate(labels, np.eye(5), "perfect", "test")
        self.assertEqual(summary["Accuracy"], 1.0)
        self.assertTrue(np.array_equal(matrix, np.eye(5)))
        self.assertTrue(all(row["Sensitivity"] == row["Specificity"] == 1.0 for row in rows))

    def test_loader_uses_baseline_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "baseline fundus images" / "00123"
            folder.mkdir(parents=True)
            (folder / "baseline.jpg").touch()
            (folder / "._baseline.jpg").touch()
            pd.DataFrame({"ID": [123], "At-risk Eye Grade（Worse eye）": [3]}).to_excel(
                root / "Organized_Data of Patients.xlsx", sheet_name="2 year follow-up", index=False)
            patients = load_patients(root)
            self.assertEqual(patients[123]["grade"], 3)
            self.assertEqual([p.name for p in patients[123]["paths"]], ["baseline.jpg"])


if __name__ == "__main__":
    unittest.main()
