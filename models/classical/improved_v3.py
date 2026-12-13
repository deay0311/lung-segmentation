import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from evaluation.evaluate import check_output
from evaluation.io_utils import load_png, read_split, save_png


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def improved_v3(image):
    """Improved V3 lung segmentation."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)

    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    foreground_mask = np.where(image > 5, 255, 0).astype(np.uint8)
    binary = cv2.bitwise_and(binary, foreground_mask)

    kernel = np.ones((3, 3), np.uint8)

    opened = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )
    closed = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, kernel
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(closed, connectivity=8)
    )

    result = np.zeros_like(closed)
    left_candidates = []
    right_candidates = []

    for idx in range(1, num_labels):
        center_x = centroids[idx][0]
        area = stats[idx, cv2.CC_STAT_AREA]

        if 45 <= center_x <= 130:
            left_candidates.append((idx, area))
        elif 135 <= center_x <= 220:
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
        description="Run Improved V3 lung segmentation."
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
    output_dir = check_output(get_output_dir(args.split, args.output_dir))
    expected_count = 96 if args.split == "train" else 21
    filenames = read_split(split_file, expected_count)
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"Split: {args.split}")
    print(f"Images: {image_dir}")
    print(f"Output: {output_dir}")
    print(f"Number of images: {len(filenames)}")

    times = []

    for filename in filenames:
        image = load_png(image_dir / filename, (256, 256))

        start = time.perf_counter()
        prediction = improved_v3(image)
        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)

        prediction = np.where(prediction > 0, 255, 0).astype(np.uint8)
        output_path = output_dir / filename

        save_png(output_path, prediction)
        print(f"{filename} | {elapsed_ms:.3f} ms")

    print(f"\nCompleted: {len(filenames)} images")
    print(f"Mean processing time: {np.mean(times):.3f} ms/image")


if __name__ == "__main__":
    main()
