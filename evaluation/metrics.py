"""Pixel counts and overlap scores for uint8 masks encoded as 0 and 255."""

import numpy as np


def validate_mask(mask, name):
    if mask.ndim != 2 or mask.size == 0 or mask.dtype != np.uint8:
        raise ValueError(f"{name}: expected a non-empty single-channel uint8 mask; "
                         f"got shape={mask.shape}, dtype={mask.dtype}")
    if np.any((mask != 0) & (mask != 255)):
        raise ValueError(f"{name}: expected only 0 and 255; got {np.unique(mask)}")


def pixel_classes(truth, prediction):
    validate_mask(truth, "ground truth")
    validate_mask(prediction, "prediction")
    if truth.shape != prediction.shape:
        raise ValueError(f"prediction: expected shape {truth.shape}; got {prediction.shape}")
    actual = truth == 255
    predicted = prediction == 255
    return {
        "tp": actual & predicted,
        "fp": ~actual & predicted,
        "fn": actual & ~predicted,
        "tn": ~actual & ~predicted,
    }


def overlap_scores(tp, fp, fn):
    """Two empty foregrounds receive Dice and IoU of 1.0."""
    union = tp + fp + fn
    if union == 0:
        return {"dice": 1.0, "iou": 1.0}
    return {"dice": 2 * tp / (tp + union), "iou": tp / union}


def measure_classes(classes):
    counts = {name: int(np.count_nonzero(region)) for name, region in classes.items()}
    total_pixels = classes["tp"].size
    if sum(counts.values()) != total_pixels:
        raise ValueError("Pixel classification does not account for every pixel")
    return {**overlap_scores(counts["tp"], counts["fp"], counts["fn"]),
            **counts, "total_pixels": total_pixels}


def evaluate_masks(truth, prediction):
    return measure_classes(pixel_classes(truth, prediction))
