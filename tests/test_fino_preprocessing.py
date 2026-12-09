import csv
import importlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.fino_preprocessing import (
    load_depth_crop,
    normalize_depth,
    pad_mfcc,
    select_frame_indices,
)
from src.fino_evaluation import binary_classification_metrics, split_indices_from_manifest


class FinoPreprocessingTests(unittest.TestCase):
    def test_load_depth_crop_preserves_16_bit_values(self):
        source = np.arange(16, dtype=np.uint16).reshape(4, 4) * 256
        image = Image.fromarray(source)
        with patch("src.fino_preprocessing.Image.open") as open_image:
            open_image.return_value.__enter__.return_value = image
            crop = load_depth_crop("depth.tiff", (1, 1, 3, 3))

        self.assertEqual(crop.dtype, np.float32)
        np.testing.assert_array_equal(crop, source[1:3, 1:3].astype(np.float32))

    def test_normalize_depth_keeps_distinct_depth_values(self):
        depth = np.array([[0, 1280, 2560]], dtype=np.float32)

        normalized = normalize_depth(depth, 2560.0)

        np.testing.assert_allclose(normalized, [[0.0, 0.5, 1.0]])

    def test_validation_sampling_is_repeatable_and_uses_eight_valid_frames(self):
        frames = [{"depth_avg": 1000.0} for _ in range(24)]

        first = select_frame_indices(frames, 500.0, 8, training=False)
        second = select_frame_indices(frames, 500.0, 8, training=False)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 8)
        self.assertTrue(np.all((first >= 0) & (first < len(frames))))

    def test_sampling_uses_only_valid_frames_when_segments_are_short(self):
        frames = [
            {"depth_avg": 100.0},
            {"depth_avg": 1000.0},
            {"depth_avg": 100.0},
            {"depth_avg": 1000.0},
        ]

        selected = select_frame_indices(frames, 500.0, 8, training=False)

        self.assertEqual(len(selected), 8)
        self.assertTrue(set(selected).issubset({1, 3}))

    def test_pad_mfcc_preserves_fractional_values_and_pre_pads(self):
        mfcc = np.array([[1.25, -0.5], [2.75, 3.125]], dtype=np.float32)

        padded = pad_mfcc(mfcc, max_frames=4)

        self.assertEqual(padded.dtype, np.float32)
        np.testing.assert_allclose(padded[:2], np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_allclose(padded[2:], mfcc)

    def test_pad_mfcc_keeps_the_final_windows_when_truncating(self):
        mfcc = np.arange(12, dtype=np.float32).reshape(6, 2) + 0.25

        padded = pad_mfcc(mfcc, max_frames=3)

        np.testing.assert_allclose(padded, mfcc[-3:])

    def test_split_indices_follow_manifest_not_record_order(self):
        records = [
            {"action": "push", "bag_no": 2},
            {"action": "pour", "bag_no": 1},
        ]
        manifest = {"train": ["pour/1"], "evaluation": ["push/2"]}

        train_indices, evaluation_indices = split_indices_from_manifest(records, manifest)

        self.assertEqual(train_indices, [1])
        self.assertEqual(evaluation_indices, [0])

    def test_binary_metrics_reports_per_class_and_confusion_matrix(self):
        metrics = binary_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])

        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(metrics["classes"]["failure"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["weighted"]["f1"], 0.7333333333333334)

    def test_committed_manifest_has_a_complete_disjoint_partition(self):
        manifest_path = Path(__file__).parents[1] / "splits" / "failure_70_30_seed42.json"
        with manifest_path.open(encoding="utf-8") as file:
            manifest = json.load(file)

        train_keys = set(manifest["train"])
        evaluation_keys = set(manifest["evaluation"])
        self.assertEqual(len(manifest["train"]), 157)
        self.assertEqual(len(manifest["evaluation"]), 72)
        self.assertTrue(train_keys.isdisjoint(evaluation_keys))
        self.assertEqual(len(train_keys | evaluation_keys), 229)

    def test_committed_manifest_matches_local_failure_records(self):
        repository_root = Path(__file__).parents[1]
        dataset_root = repository_root / "failnet_dataset"
        records = []
        for action_directory in (dataset_root / "rgb_imgs").iterdir():
            with (action_directory / "annotation.txt").open(newline="", encoding="utf-8") as file:
                labels = {int(row["name"]): int(row["label"]) for row in csv.DictReader(file)}
            for run_directory in action_directory.iterdir():
                if run_directory.is_dir() and run_directory.name.isdigit():
                    bag_no = int(run_directory.name)
                    if bag_no in labels and (dataset_root / "audio" / action_directory.name / f"{bag_no}.wav").is_file():
                        records.append({"action": action_directory.name, "bag_no": bag_no})

        with (repository_root / "splits" / "failure_70_30_seed42.json").open(encoding="utf-8") as file:
            manifest = json.load(file)
        train_indices, evaluation_indices = split_indices_from_manifest(records, manifest)

        self.assertEqual(len(records), 229)
        self.assertEqual(len(train_indices), 157)
        self.assertEqual(len(evaluation_indices), 72)

    def test_operation_data_import_has_no_training_side_effect(self):
        module = importlib.import_module("src.fino_operation_data")

        self.assertTrue(callable(module.build_operation_records))
        self.assertTrue(callable(module.build_operation_loaders))
        self.assertFalse(hasattr(module, "model"))


if __name__ == "__main__":
    unittest.main()
