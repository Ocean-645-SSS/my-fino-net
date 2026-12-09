"""Helpers for manual-onset parsing and append-only FINO-Net run history."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_REQUIRED_CONFIG_KEYS = {
    "modality",
    "preprocessing_protocol",
    "img_path",
    "depth_path",
    "audio_path",
    "n_sample_frames",
    "img_size",
    "depth_thresh",
    "audio_max_frames",
    "lr",
    "n_epoch",
    "batch_size",
    "dropout_p",
    "split_manifest_path",
    "output_dir",
    "test_evaluation",
    "class_weighting",
    "flip",
    "jitter",
    "j_brightness",
    "j_contrast",
    "j_saturation",
    "j_hue",
    "color_jitter_targets",
    "normalize",
    "evaluation_frame_sampling",
}
_PATH_CONFIG_KEYS = {"img_path", "depth_path", "audio_path", "split_manifest_path", "output_dir"}


def load_fino_config(path: Path) -> dict:
    """Load and validate a FINO experiment configuration.

    Dataset and split paths in checked-in configurations are interpreted from
    the repository root, not from the caller's current working directory.
    This keeps ``python src/train_autodl_0.py`` and module-based invocation on
    the same data partition.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("FINO configuration must be a JSON object")

    missing = _REQUIRED_CONFIG_KEYS - config.keys()
    if missing:
        raise ValueError(f"Missing FINO configuration keys: {sorted(missing)}")

    if config["modality"] != "RGB-D-A":
        raise ValueError("FINO baseline modality must be 'RGB-D-A'")
    if config["preprocessing_protocol"] != "paper_notebook":
        raise ValueError("FINO paper-aligned preprocessing_protocol must be 'paper_notebook'")
    if config["n_sample_frames"] != 8:
        raise ValueError("FINO paper-aligned baseline requires exactly 8 sampled frames")
    if config["img_size"] != 224:
        raise ValueError("FINO paper-aligned baseline requires img_size=224")
    if config["lr"] != 1e-6:
        raise ValueError("FINO paper-aligned baseline requires lr=1e-6")
    smoke_test = config.get("smoke_test", False)
    if not isinstance(smoke_test, bool):
        raise ValueError("smoke_test must be a boolean")
    if smoke_test:
        for key in ("n_epoch", "batch_size"):
            if type(config[key]) is not int or config[key] <= 0:
                raise ValueError(f"Smoke test requires a positive integer {key}")
    if type(config["n_epoch"]) is not int or config["n_epoch"] <= 0:
        raise ValueError("FINO training requires a positive integer n_epoch")
    if not smoke_test and config["batch_size"] != 16:
        raise ValueError("FINO paper-aligned baseline requires batch_size=16")
    if config["dropout_p"] != 0.4:
        raise ValueError("FINO paper-aligned baseline requires dropout_p=0.4")
    if config["test_evaluation"] != "final_epoch_only":
        raise ValueError("FINO paper-aligned test_evaluation must be 'final_epoch_only'")
    if config["class_weighting"] is not False:
        raise ValueError("FINO paper-aligned baseline must use unweighted cross entropy")
    if config["flip"] is not True or config["jitter"] is not True:
        raise ValueError("FINO paper-aligned baseline requires horizontal flip and ColorJitter")
    if config["normalize"] is not False:
        raise ValueError("FINO paper-aligned baseline must not apply dataset normalization")
    if config["evaluation_frame_sampling"] != "random":
        raise ValueError("FINO paper-aligned baseline requires random evaluation frame sampling")
    if config["color_jitter_targets"] != "shared_rgb_depth":
        raise ValueError("FINO ColorJitter must be shared by RGB and depth frames")
    jitter_parameters = ("j_brightness", "j_contrast", "j_saturation", "j_hue")
    if any(config[key] != 0.2 for key in jitter_parameters):
        raise ValueError("FINO paper-aligned ColorJitter parameters must all equal 0.2")

    for key in _PATH_CONFIG_KEYS & config.keys():
        candidate = Path(config[key])
        config[key] = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

    return config


def parse_manual_onset(value, confidence):
    """Return a positive manual onset timestamp or None, plus normalized confidence."""
    normalized_confidence = str(confidence or "not_available").strip().lower()
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None, normalized_confidence
    if timestamp <= 0:
        return None, normalized_confidence
    return timestamp, normalized_confidence


def append_run_summary(path, row):
    """Append one summary row, creating the CSV and header on the first run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row)
    write_header = not path.exists() or path.stat().st_size == 0

    if not write_header:
        with path.open(newline="", encoding="utf-8") as file:
            existing_fields = csv.DictReader(file).fieldnames
        if existing_fields != fieldnames:
            raise ValueError(
                f"Run-history columns changed for {path}: "
                f"existing={existing_fields}, new={fieldnames}"
            )

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
