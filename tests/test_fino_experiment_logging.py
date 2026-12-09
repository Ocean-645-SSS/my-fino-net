import csv
import unittest

from src.fino_experiment_logging import append_run_summary, parse_manual_onset


class FinoExperimentLoggingTests(unittest.TestCase):
    def test_parse_manual_onset_accepts_positive_timestamp(self):
        self.assertEqual(parse_manual_onset("123.4", "HIGH"), (123.4, "high"))

    def test_parse_manual_onset_rejects_blank_and_negative_values(self):
        self.assertEqual(parse_manual_onset("", "low"), (None, "low"))
        self.assertEqual(parse_manual_onset("-1", "low"), (None, "low"))

    def test_append_run_summary_appends_without_replacing_previous_rows(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as directory:
            path = Path(directory) / "results" / "fino_run_history.csv"
            append_run_summary(path, {"run_id": "one", "best_f1": 0.5})
            append_run_summary(path, {"run_id": "two", "best_f1": 0.7})

            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(rows, [
            {"run_id": "one", "best_f1": "0.5"},
            {"run_id": "two", "best_f1": "0.7"},
        ])


if __name__ == "__main__":
    unittest.main()
