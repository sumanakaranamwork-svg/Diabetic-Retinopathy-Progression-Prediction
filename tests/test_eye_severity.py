import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eye_severity import GRADES, patient_splits, processed_image
from eye_training import balance_training, evaluate_test, metric_tables


class EyeSeverityTests(unittest.TestCase):
    def test_patient_splits_keep_eyes_and_visits_together(self):
        rows = [{"patient_id": g * 10 + p, "grade": g, "eye": eye, "visit": visit}
                for g in GRADES for p in range(6)
                for eye in ("OD", "OS") for visit in ("baseline", "followup")]
        frame = pd.DataFrame(rows)
        mapping = patient_splits(frame)
        frame["split"] = frame.patient_id.map(mapping)
        self.assertTrue((frame.groupby("patient_id").split.nunique() == 1).all())
        for _, part in frame.groupby("split"):
            self.assertEqual(set(part.grade), set(GRADES))

    def test_crop_masks_corner_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            image = Image.new("RGB", (600, 500), "black")
            draw = ImageDraw.Draw(image)
            draw.ellipse((100, 40, 500, 440), fill=(120, 60, 30))
            draw.text((550, 470), "R", fill="white")
            image.save(path)
            processed = processed_image(path)
            self.assertEqual(processed.shape, (320, 320, 3))
            self.assertEqual(int(processed[0, 0].sum()), 0)

    def test_balance_only_training_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for grade in GRADES:
                for i in range(3 if grade == 1 else 1):
                    name = f"{grade}_{i}.png"
                    im = Image.new("RGB", (320, 320), "black")
                    ImageDraw.Draw(im).ellipse((15, 15, 305, 305), fill=(140, 75, 35))
                    im.save(root / name)
                    rows.append({"patient_id": grade * 10 + i, "grade": grade, "split": "train", "image": name})
            rows.append({"patient_id": 999, "grade": 1, "split": "validation", "image": "not_used.png"})
            balanced = balance_training(pd.DataFrame(rows), root)
            self.assertEqual(balanced.grade.value_counts().to_dict(), {g: 3 for g in GRADES})
            self.assertNotIn(999, set(balanced.patient_id))
            self.assertEqual(int(balanced.augmented.sum()), 8)
            self.assertTrue(all((root / p).exists() for p in balanced.image))

    def test_metrics_and_test_lock(self):
        summary, table, cm = metric_tables(np.arange(5), np.eye(5))
        self.assertEqual(summary["accuracy"], 1)
        self.assertTrue((table.sensitivity == 1).all())
        self.assertTrue(np.array_equal(cm, np.eye(5)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([{"split": "test"}]).to_csv(root / "labels.csv", index=False)
            (root / "test_started.json").write_text("{}")
            with patch("eye_training.load_model", return_value=(None, None)), self.assertRaises(FileExistsError):
                evaluate_test(root, root / "results")


if __name__ == "__main__":
    unittest.main()
