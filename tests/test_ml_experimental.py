# START AI
"""Synthetic, fast tests for the independent classical-ML workflow."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.features_experimental import (
    REPRESENTATIONS,
    compose_representation,
    compose_representation_batch,
    extract_feature_families,
)
from src.ml_evaluation import bootstrap_confidence_intervals, calculate_metrics, mcnemar_exact
from src.ml_models_experimental import get_model_grids
from src.split_dataset import CLASS_NAMES, create_manifest


def _save_test_image(path: Path, class_index: int, sample_index: int) -> None:
    yy, xx = np.indices((24, 32))
    red = (class_index * 23 + sample_index * 9 + xx) % 256
    green = (class_index * 17 + sample_index * 11 + yy) % 256
    blue = (xx * 3 + yy * 5 + sample_index * 7) % 256
    Image.fromarray(np.stack((red, green, blue), axis=-1).astype(np.uint8)).save(path, format="JPEG")


class ExperimentalFeatureTests(unittest.TestCase):
    def test_feature_families_and_representations_are_finite_and_fixed_length(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "fixture.png"
            yy, xx = np.indices((96, 72))
            pixels = np.stack((xx * 3 % 256, yy * 2 % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)
            Image.fromarray(pixels).save(image_path)
            families = extract_feature_families(image_path)

        self.assertEqual(set(families), {"color_rgb", "color_hsv", "color_lab", "texture", "shape"})
        self.assertTrue(all(np.isfinite(values).all() for values in families.values()))
        vectors = {name: compose_representation(families, name) for name in REPRESENTATIONS}
        self.assertTrue(all(vector.ndim == 1 and len(vector) > 0 for vector in vectors.values()))
        batch = compose_representation_batch(
            {name: np.stack((values, values)) for name, values in families.items()}, "all"
        )
        self.assertEqual(batch.shape, (2, len(vectors["all"])))


class ManifestTests(unittest.TestCase):
    def test_duplicates_corruption_and_group_split_are_audited(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            for class_index, class_name in enumerate(CLASS_NAMES):
                class_dir = data_dir / "versions" / "1" / class_name / class_name
                class_dir.mkdir(parents=True)
                for sample_index in range(6):
                    _save_test_image(class_dir / f"sample-{sample_index}.jpg", class_index, sample_index)

            class_zero = data_dir / "versions" / "1" / CLASS_NAMES[0] / CLASS_NAMES[0]
            class_one = data_dir / "versions" / "1" / CLASS_NAMES[1] / CLASS_NAMES[1]
            shutil.copyfile(class_zero / "sample-1.jpg", class_zero / "duplicate.jpg")
            shutil.copyfile(class_zero / "sample-0.jpg", class_one / "mislabeled-copy.jpg")
            corrupt_path = data_dir / "versions" / "1" / CLASS_NAMES[-1] / CLASS_NAMES[-1] / "corrupt.jpg"
            corrupt_path.write_bytes(b"not a decodable image")

            metadata_dir = root / "metadata"
            audit = create_manifest(data_dir, metadata_dir, random_state=42, test_size=0.2)
            splits = pd.read_csv(metadata_dir / "splits.csv")
            inventory = pd.read_csv(metadata_dir / "image_inventory.csv", dtype=str).fillna("")
            excluded = pd.read_csv(metadata_dir / "excluded_images.csv")

            self.assertEqual(audit["image_count"], 51)
            self.assertEqual(audit["eligible_image_count"], 47)
            self.assertEqual(audit["exact_duplicate_groups"], 2)
            self.assertEqual(audit["conflicting_duplicate_groups"], 1)
            self.assertEqual(audit["conflicting_duplicate_images_removed"], 2)
            self.assertEqual(audit["same_label_duplicate_images_removed"], 1)
            self.assertEqual(audit["corrupt_image_count"], 1)
            self.assertEqual(audit["split_group_overlap"], 0)
            self.assertEqual(list(splits.columns), ["image_path", "class_name", "split"])
            self.assertEqual(json.loads((metadata_dir / "class_names.json").read_text()), CLASS_NAMES)
            self.assertEqual(set(splits["split"]), {"train", "test"})
            self.assertEqual(set(splits["class_name"]), set(CLASS_NAMES))
            self.assertEqual(
                set(inventory.loc[inventory["status"] == "excluded", "exclusion_reason"]),
                {
                    "exact_duplicate_same_label",
                    "exact_duplicate_conflicting_labels",
                    "corrupt_image",
                },
            )
            train_paths = set(splits.loc[splits["split"] == "train", "image_path"])
            test_paths = set(splits.loc[splits["split"] == "test", "image_path"])
            self.assertFalse(train_paths & test_paths)
            self.assertEqual(len(excluded), 4)


class ModelAndMetricTests(unittest.TestCase):
    def test_model_grids_are_pipeline_based_and_end_in_clf(self) -> None:
        models = get_model_grids()
        self.assertTrue({"Dummy", "RandomForest", "ExtraTrees", "KNN", "LinearSVM", "SVM_RBF",
                         "LogisticRegression", "GradientBoosting", "HistGradientBoosting",
                         "GaussianNB", "MLP"}.issubset(models))
        for pipeline, _ in models.values():
            self.assertEqual(pipeline.steps[-1][0], "clf")

    def test_multiclass_metrics_bootstrap_and_mcnemar(self) -> None:
        y_true = np.asarray(CLASS_NAMES * 2)
        y_pred = y_true.copy()
        y_pred[0] = CLASS_NAMES[1]
        scores = np.eye(len(CLASS_NAMES))[np.asarray([CLASS_NAMES.index(name) for name in y_pred])]
        overall, per_class, matrix = calculate_metrics(y_true, y_pred, CLASS_NAMES, y_proba=scores)
        self.assertAlmostEqual(overall["accuracy"], 15 / 16)
        self.assertEqual(matrix.sum(), len(y_true))
        self.assertEqual(len(per_class), len(CLASS_NAMES))
        self.assertIsNotNone(overall["roc_auc_ovr_macro"])
        intervals = bootstrap_confidence_intervals(y_true, y_pred, CLASS_NAMES, n_bootstrap=25)
        self.assertEqual(len(intervals["accuracy_95_percentile"]), 2)
        paired = mcnemar_exact(y_true, y_true, y_pred)
        self.assertEqual(paired["discordant_pairs"], 1)
        self.assertEqual(paired["exact_two_sided_p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
# END AI