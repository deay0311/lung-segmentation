import argparse
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def baseline(image):
    """Classical baseline lung segmentation."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)

    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    height, width = image.shape
    roi = np.zeros((height, width), dtype=np.uint8)
    roi_y1, roi_y2 = int(height * 0.08), int(height * 0.95)
    roi_x1, roi_x2 = int(width * 0.08), int(width * 0.92)
    roi[roi_y1:roi_y2, roi_x1:roi_x2] = 255
    binary = cv2.bitwise_and(binary, roi)

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    opened = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, open_kernel
    )
    closed = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, close_kernel
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(closed, connectivity=8)
    )

    result = np.zeros_like(image, dtype=np.uint8)
    min_area = int(height * width * 0.005)
    max_area = int(height * width * 0.35)
    center_x = width / 2

    left_candidates = []
    right_candidates = []

    for idx in range(1, num_labels):
        area = stats[idx, cv2.CC_STAT_AREA]
        cx = centroids[idx][0]

        if min_area <= area <= max_area:
            if cx < center_x:
                left_candidates.append((idx, area))
            else:
                right_candidates.append((idx, area))

    if left_candidates:
        left_idx = max(left_candidates, key=lambda item: item[1])[0]
        result[labels == left_idx] = 255

    if right_candidates:
        right_idx = max(right_candidates, key=lambda item: item[1])[0]
        result[labels == right_idx] = 255

    return result


def get_output_dir(split, custom_output_dir=None):
    if custom_output_dir:
        return Path(custom_output_dir)

    if split == "test":
        return PROJECT_ROOT / "results" / "classical" / "predictions"

    return PROJECT_ROOT / "results" / "classical" / f"{split}_predictions"


def main():
    parser = argparse.ArgumentParser(
        description="Run classical baseline lung segmentation."
    )
    parser.add_argument(
        "--split", choices=["train", "val", "test"], default="val"
    )
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    split_file = PROJECT_ROOT / "data" / "splits" / f"{args.split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    image_dir = args.input_dir or (
        PROJECT_ROOT / "data" / "processed" / args.split / "images"
    )
    output_dir = get_output_dir(args.split, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filenames = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not filenames:
        raise RuntimeError(f"No filenames found in {split_file}")

    print(f"Split: {args.split}")
    print(f"Images: {image_dir}")
    print(f"Output: {output_dir}")
    print(f"Number of images: {len(filenames)}")

    times = []

    for filename in filenames:
        image_path = image_dir / filename
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        if image.shape != (256, 256):
            raise ValueError(
                f"Expected 256x256 image, got {image.shape}: {filename}"
            )

        start = time.perf_counter()
        prediction = baseline(image)
        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)

        prediction = np.where(prediction > 0, 255, 0).astype(np.uint8)
        output_path = output_dir / filename

        if not cv2.imwrite(str(output_path), prediction):
            raise RuntimeError(f"Could not save prediction: {output_path}")

        print(f"{filename} | {elapsed_ms:.3f} ms")

    print(f"\nCompleted: {len(filenames)} images")
    print(f"Mean processing time: {np.mean(times):.3f} ms/image")


if __name__ == "__main__":
    main()
