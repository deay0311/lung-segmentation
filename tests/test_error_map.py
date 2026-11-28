import cv2
import numpy as np
import pytest

from evaluation.error_map import render_maps
from evaluation.io_utils import save_png
from evaluation.metrics import pixel_classes


def test_saved_colors_and_overlay(tmp_path):
    truth = np.array([[255, 0, 255, 0]], np.uint8)
    prediction = np.array([[255, 255, 0, 0]], np.uint8)
    image = np.full(truth.shape, 100, np.uint8)
    maps = render_maps(pixel_classes(truth, prediction), image)
    expected_rgb = {
        "classification_maps": [[0, 255, 0], [255, 0, 0], [0, 0, 255], [0, 0, 0]],
        "error_maps": [[0, 0, 0], [255, 0, 0], [0, 0, 255], [0, 0, 0]],
        "overlays": [[100, 100, 100], [170, 55, 55], [55, 55, 170], [100, 100, 100]],
    }
    for name, colors in expected_rgb.items():
        path = tmp_path / f"{name}.png"
        save_png(path, maps[name])
        decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded[0, :, ::-1], colors)
    assert np.all(image == 100)


@pytest.mark.parametrize("alpha", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_alpha(alpha):
    mask = np.zeros((1, 1), np.uint8)
    with pytest.raises(ValueError, match="alpha"):
        render_maps(pixel_classes(mask, mask), mask, alpha)
