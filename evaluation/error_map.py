"""Build OpenCV BGR visualizations without modifying the inputs."""

import cv2
import numpy as np

COLORS = {"tp": (0, 255, 0), "fp": (0, 0, 255), "fn": (255, 0, 0)}


def validate_alpha(alpha):
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha: expected a value between 0 and 1; got {alpha}")


def render_maps(classes, image, alpha=0.45):
    validate_alpha(alpha)
    shape = classes["tp"].shape
    if image.shape != shape or image.dtype != np.uint8:
        raise ValueError(f"X-ray: expected grayscale uint8 with shape {shape}; "
                         f"got shape={image.shape}, dtype={image.dtype}")

    errors = np.zeros((*shape, 3), dtype=np.uint8)
    for name in ("fp", "fn"):
        errors[classes[name]] = COLORS[name]

    classification = errors.copy()
    classification[classes["tp"]] = COLORS["tp"]

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    error_pixels = classes["fp"] | classes["fn"]
    overlay[error_pixels] = np.rint(
        (1 - alpha) * overlay[error_pixels] + alpha * errors[error_pixels]
    ).astype(np.uint8)
    return {"error_maps": errors, "classification_maps": classification, "overlays": overlay}
