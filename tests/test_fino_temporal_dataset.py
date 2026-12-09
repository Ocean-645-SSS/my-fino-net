import tempfile
import unittest
from pathlib import Path

from src.fino_temporal_dataset import (
    audio_window_is_available,
    build_temporal_windows,
    load_temporal_annotations,
    select_window_frame_indices,
)


class TemporalDatasetTests(unittest.TestCase):
    def test_failure_window_label_switches_at_the_first_endpoint_at_or_after_onset(self):
        frames = tuple({"timestamp": float(value), "depth_avg": 900.0} for value in range(5))

        windows = build_temporal_windows(
            action="push",
            bag_no=1,
            frames=frames,
            audio_path="1.wav",
            bag_label=1,
            failure_onset=3.0,
            confidence="high",
            window_seconds=2.0,
            stride_seconds=1.0,
        )

        self.assertEqual([window.label for window in windows], [0, 1, 1])
        self.assertEqual([window.audio_offset_seconds for window in windows], [0.0, 1.0, 2.0])

    def test_success_windows_are_always_normal(self):
        frames = tuple({"timestamp": float(value), "depth_avg": 900.0} for value in range(4))

        windows = build_temporal_windows(
            action="place",
            bag_no=7,
            frames=frames,
            audio_path="7.wav",
            bag_label=0,
            failure_onset=None,
            confidence="not_available",
            window_seconds=2.0,
            stride_seconds=1.0,
        )

        self.assertEqual([window.label for window in windows], [0, 0])

    def test_label_uses_the_final_observed_frame_not_an_unseen_interval_endpoint(self):
        frames = tuple({"timestamp": value, "depth_avg": 900.0} for value in (0.0, 1.2, 2.2, 3.2))

        windows = build_temporal_windows(
            action="pour",
            bag_no=2,
            frames=frames,
            audio_path="2.wav",
            bag_label=1,
            failure_onset=3.0,
            confidence="medium",
            window_seconds=3.0,
            stride_seconds=1.0,
        )

        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].end_timestamp, 2.2)
        self.assertEqual(windows[0].label, 0)

    def test_failure_annotation_requires_start_and_valid_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            annotation_path = Path(directory) / "annotation.txt"
            annotation_path.write_text("name,label,start,confidence\n1,1,,high\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "positive timestamp"):
                load_temporal_annotations(annotation_path)

            annotation_path.write_text("name,label,start,confidence\n1,1,123.4,unknown\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "confidence"):
                load_temporal_annotations(annotation_path)

    def test_low_confidence_failure_without_onset_is_marked_for_temporal_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            annotation_path = Path(directory) / "annotation.txt"
            annotation_path.write_text("name,label,start,confidence\n1,1,-1,low\n", encoding="utf-8")

            annotation = load_temporal_annotations(annotation_path)[1]

        self.assertIsNone(annotation.failure_onset)
        self.assertFalse(annotation.temporal_supervision)

    def test_historical_annotation_for_missing_sequence_is_ignored_when_scope_is_given(self):
        with tempfile.TemporaryDirectory() as directory:
            annotation_path = Path(directory) / "annotation.txt"
            annotation_path.write_text(
                "name,label,start,confidence\n1,1,123.4,high\n47,1,,\n",
                encoding="utf-8",
            )

            annotations = load_temporal_annotations(annotation_path, required_bag_nos={1})

        self.assertEqual(set(annotations), {1})
        self.assertEqual(annotations[1].failure_onset, 123.4)

    def test_annotation_columns_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            annotation_path = Path(directory) / "annotation.txt"
            annotation_path.write_text("name,label\n1,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required annotation columns"):
                load_temporal_annotations(annotation_path)

    def test_evaluation_window_sampling_is_deterministic_and_stays_in_window(self):
        frames = tuple({"timestamp": float(value), "depth_avg": 900.0} for value in range(3))

        first = select_window_frame_indices(frames, 500.0, 8, training=False)
        second = select_window_frame_indices(frames, 500.0, 8, training=False)

        self.assertEqual(first.tolist(), second.tolist())
        self.assertTrue(set(first.tolist()).issubset({0, 1, 2}))

    def test_audio_window_requires_an_offset_before_the_wav_ends(self):
        self.assertTrue(audio_window_is_available(4.99, 5.0))
        self.assertFalse(audio_window_is_available(5.0, 5.0))


if __name__ == "__main__":
    unittest.main()
