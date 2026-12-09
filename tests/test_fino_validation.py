from pathlib import Path
import unittest
from src.fino_evaluation import split_training_validation

class ValidationSplitTests(unittest.TestCase):
    def test_split_is_reproducible_stratified_and_keeps_test_out(self):
        records = [{"bag_label": int(i >= 57)} for i in range(229)]
        original = list(range(157))
        train, val = split_training_validation(records, original)
        self.assertEqual((train, val), split_training_validation(records, original))
        self.assertEqual(set(train) | set(val), set(original))
        self.assertFalse(set(train) & set(val))
        self.assertFalse((set(train) | set(val)) & set(range(157, 229)))
        self.assertEqual(len(train), 126)
        self.assertEqual(len(val), 31)
        self.assertEqual(sum(records[i]["bag_label"] == 0 for i in val), 11)

    def test_rejects_invalid_ratio_and_insufficient_labels(self):
        for ratio in (0, 1, -0.1):
            with self.assertRaises(ValueError):
                split_training_validation([{"bag_label": 0}], [0], ratio)
        with self.assertRaises(ValueError):
            split_training_validation([{"bag_label": 0}], [0])

    def test_runner_tests_best_validation_weights_once(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        try:
            import pandas as pd
            import torch
            import torchvision
        except ImportError as error:
            self.skipTest(f"Training dependencies unavailable: {error}")
        from src import train_autodl_0 as runner
        from src.fino_experiment_logging import load_fino_config
        root = Path(__file__).resolve().parents[1]
        config = load_fino_config(root / "configs/fino_500_validation.json")
        config["n_epoch"] = 3
        records = pd.DataFrame([{"bag_label": i % 2, "action": "pour", "bag_no": i} for i in range(12)])
        model = torch.nn.Linear(1, 1)
        calls = []
        def train(model, loader, optimizer, epoch, device):
            with torch.no_grad(): model.weight.fill_(epoch)
            return {"weighted": {"f1": 0.99}}
        def evaluate(model, loader, device, split_name="Held-out test", epoch="final"):
            calls.append((split_name, float(model.weight.item())))
            score = {1: 0.6, 2: 0.9, 3: 0.7}.get(epoch, 0.5)
            return {"weighted": {"f1": score, "precision": score, "recall": score}}
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "input.json"
            manifest.write_text("{}", encoding="utf-8")
            config["split_manifest_path"] = manifest
            with patch.object(runner, "load_fino_config", return_value=config), patch.object(runner, "apply_dataset_override", side_effect=lambda c: c), patch.object(runner, "build_operation_records", return_value=records), patch.object(runner, "split_indices_from_manifest", return_value=(list(range(10)), [10, 11])), patch.object(runner, "build_operation_loaders", return_value=([], [])), patch.object(runner, "FinonetRGBDA", return_value=model), patch.object(runner, "train_epoch", side_effect=train), patch.object(runner, "evaluate_once", side_effect=evaluate):
                runner.main(["--config", str(root / "configs/fino_500_validation.json"), "--output-dir", directory])
            checkpoints = list((Path(directory) / "checkpoints").glob("final_*.pth"))
            saved = torch.load(checkpoints[0], weights_only=True)
            self.assertEqual(saved["selected_epoch"], 2)
        self.assertEqual(calls, [("Validation", 1.0), ("Validation", 2.0), ("Validation", 3.0), ("Held-out test", 2.0)])
