import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.fino_experiment_logging import load_fino_config


ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "paper_aligned_fino.json"


class FinoConfigTests(unittest.TestCase):
    def test_500_epoch_config_preserves_other_settings(self):
        original = load_fino_config(CONFIG_PATH)
        shortened = load_fino_config(ROOT / "configs" / "paper_aligned_fino_500.json")
        self.assertEqual(shortened["n_epoch"], 500)
        self.assertEqual(shortened, {**original, "n_epoch": 500})

    def test_loader_rejects_invalid_epoch_counts(self):
        original = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for value in (0, -1, 500.5, True, "500"):
                with self.subTest(value=value):
                    path.write_text(json.dumps({**original, "n_epoch": value}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "positive integer n_epoch"):
                        load_fino_config(path)

    def test_paper_aligned_config_records_fixed_test_protocol(self):
        config = load_fino_config(CONFIG_PATH)

        self.assertEqual(config["modality"], "RGB-D-A")
        self.assertEqual(config["preprocessing_protocol"], "paper_notebook")
        self.assertEqual(config["n_sample_frames"], 8)
        self.assertEqual(config["img_size"], 224)
        self.assertEqual(config["lr"], 1e-6)
        self.assertEqual(config["n_epoch"], 1000)
        self.assertEqual(config["batch_size"], 16)
        self.assertEqual(config["dropout_p"], 0.4)
        self.assertEqual(config["test_evaluation"], "final_epoch_only")
        self.assertIs(config["class_weighting"], False)
        self.assertIs(config["flip"], True)
        self.assertIs(config["normalize"], False)
        self.assertEqual(config["evaluation_frame_sampling"], "random")
        self.assertEqual(config["color_jitter_targets"], "shared_rgb_depth")
        self.assertEqual(
            [config[key] for key in ("j_brightness", "j_contrast", "j_saturation", "j_hue")],
            [0.2, 0.2, 0.2, 0.2],
        )

    def test_loader_resolves_repository_relative_paths(self):
        config = load_fino_config(CONFIG_PATH)

        self.assertEqual(
            config["split_manifest_path"],
            ROOT / "splits" / "failure_70_30_seed42.json",
        )
        self.assertEqual(config["img_path"], ROOT / "failnet_dataset" / "rgb_imgs")
        self.assertEqual(config["output_dir"], ROOT / "results" / "paper_aligned_fino")

    def test_loader_rejects_missing_required_keys(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps({"n_sample_frames": 8}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Missing FINO configuration keys"):
                load_fino_config(path)


if __name__ == "__main__":
    unittest.main()
