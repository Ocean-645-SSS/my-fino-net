import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.fino_models import (
    FinoNetRGBD,
    FinoNetRGBDClassifier,
    FinonetRGBDA,
    load_rgbd_initialization,
)


class FinoModelTests(unittest.TestCase):
    def test_rgbd_classifier_keeps_a_compatible_encoder_and_two_class_head(self):
        model = FinoNetRGBDClassifier(dropout_p=0.4)

        self.assertIsInstance(model.encoder, FinoNetRGBD)
        self.assertEqual(model.classifier[-1].out_features, 2)

    def test_load_rgbd_initialization_accepts_bare_rgbd_state(self):
        source = FinoNetRGBD(dropout_p=0.4)
        destination = FinonetRGBDA(dropout_p=0.4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "self_pretrained_rgbd.pth"
            torch.save(source.state_dict(), path)

            loaded = load_rgbd_initialization(destination, path)

        self.assertEqual(loaded, len(source.state_dict()))
        self.assertTrue(torch.equal(destination.rgbd.conv1.weight, source.conv1.weight))

if __name__ == "__main__":
    unittest.main()
