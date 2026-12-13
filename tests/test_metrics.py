import numpy as np
import pytest

from evaluation.metrics import evaluate_masks


@pytest.mark.parametrize(("truth", "prediction", "dice", "iou"), [
    ([255, 0], [255, 0], 1, 1),
    ([255, 0], [0, 255], 0, 0),
    ([0, 0], [0, 0], 1, 1),
    ([255, 0], [0, 0], 0, 0),
    ([0, 0], [255, 0], 0, 0),
])
def test_overlap(truth, prediction, dice, iou):
    result = evaluate_masks(np.array([truth], np.uint8), np.array([prediction], np.uint8))
    assert (result["dice"], result["iou"]) == (dice, iou)


def test_partial_overlap_and_input_preservation():
    truth = np.array([[255, 255, 255, 0, 0]], np.uint8)
    prediction = np.array([[255, 255, 0, 255, 0]], np.uint8)
    original_truth, original_prediction = truth.copy(), prediction.copy()
    assert evaluate_masks(truth, prediction) == {
        "tp": 2, "fp": 1, "fn": 1, "tn": 1, "total_pixels": 5, "dice": 4 / 6, "iou": 0.5,
    }
    np.testing.assert_array_equal(truth, original_truth)
    np.testing.assert_array_equal(prediction, original_prediction)


@pytest.mark.parametrize("invalid", [
    np.zeros((2, 1), np.uint8),
    np.zeros((1, 1, 3), np.uint8),
    np.ones((1, 1), np.uint8),
    np.zeros((1, 1), np.uint16),
    np.array([[np.nan]]),
    np.array([[np.inf]]),
])
def test_invalid_mask(invalid):
    with pytest.raises(ValueError, match="prediction"):
        evaluate_masks(np.zeros((1, 1), np.uint8), invalid)
