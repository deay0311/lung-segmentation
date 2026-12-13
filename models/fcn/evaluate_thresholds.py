
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.models.segmentation import fcn_resnet50

if __package__:
    from .run_fcn import LungDataset, verify_splits
else:
    from run_fcn import LungDataset, verify_splits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
WORK = ROOT / "results" / "evaluation" / "fcn_threshold"

CHECKPOINT = WORK / "best_fcn.pth"
REFERENCE = WORK / "fcn_metrics.json"
REFERENCE_CSV = WORK / "fcn_per_image.csv"

THRESHOLDS = [round(0.4 + i * 0.025, 3) for i in range(9)]
BASELINE = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CASES = frozenset()


def load_model():
    model = fcn_resnet50(
        weights=None,
        weights_backbone=None,
        aux_loss=True,
    )

    model.classifier[4] = nn.Conv2d(512, 1, 1)
    model.aux_classifier[4] = nn.Conv2d(256, 1, 1)

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)
    model.aux_classifier = None

    return model.to(DEVICE).eval()


@torch.inference_mode()
def collect_predictions(model, split, batch_size):
    dataset = LungDataset(DATA / split, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    records = []

    for images, masks, names in loader:
        probs = torch.sigmoid(
            model(images.to(DEVICE))["out"]
        ).cpu().numpy()

        for i, name in enumerate(names):
            records.append({
                "filename": name,
                "prob": probs[i, 0],
                "mask": masks[i, 0].numpy() > 0.5,
                "image": images[i, 0].numpy(),
            })

        print(f"[{split}] {len(records)}/{len(dataset)}")

    return records


def evaluate(records, threshold):
    rows = []

    for r in records:
        pred = r["prob"] >= threshold
        gt = r["mask"]

        tp = int(np.sum(pred & gt))
        fp = int(np.sum(pred & ~gt))
        fn = int(np.sum(~pred & gt))
        tn = int(np.sum(~pred & ~gt))

        dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
        iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)

        rows.append({
            "filename": r["filename"],
            "threshold": threshold,
            "dice": dice,
            "iou": iou,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    summary = {
        "threshold": threshold,
        "dice": float(np.mean([r["dice"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
        "fp": sum(r["fp"] for r in rows),
        "fn": sum(r["fn"] for r in rows),
    }

    return summary, rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_overlay(record, threshold):
    pred = record["prob"] >= threshold
    gt = record["mask"]

    gray = (record["image"] * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float)

    colors = [
        (pred & gt, [0, 255, 0]),
        (pred & ~gt, [255, 0, 0]),
        (~pred & gt, [0, 100, 255]),
    ]

    for region, color in colors:
        rgb[region] = rgb[region] * 0.45 + np.array(color) * 0.55

    return rgb.astype(np.uint8)


def save_comparisons(records, best, output):
    folder = output / "overlays"
    folder.mkdir()

    for r in records:
        if r["filename"] not in CASES:
            continue

        before = make_overlay(r, BASELINE)
        after = make_overlay(r, best)

        combined = np.concatenate([before, after], axis=1)
        Image.fromarray(combined).save(folder / r["filename"])


def main():
    for path in [CHECKPOINT, REFERENCE, REFERENCE_CSV]:
        if not path.is_file():
            raise FileNotFoundError(path)

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))

    if reference["options"]["imagenet_norm"]:
        raise RuntimeError("Unexpected ImageNet normalization.")

    output = WORK / "threshold_experiment"
    output.mkdir(exist_ok=False)

    print(f"[INFO] Device: {DEVICE}")

    verify_splits(DATA, ROOT / "data" / "splits")
    model = load_model()

    # 1. Validation baseline reproduction
    val = collect_predictions(
        model, "val", reference["batch_size"]
    )

    baseline_val, _ = evaluate(val, BASELINE)

    val_delta = abs(
        baseline_val["dice"] - reference["best_val_dice"]
    )

    print(f"[VAL] Baseline Dice: {baseline_val['dice']:.6f}")
    print(f"[VAL] Reference difference: {val_delta:.8f}")

    if val_delta > 0.0001:
        raise RuntimeError("Validation baseline mismatch.")

    # 2. Validation-only threshold search
    summaries = []
    val_rows = []

    for threshold in THRESHOLDS:
        summary, rows = evaluate(val, threshold)
        summaries.append(summary)
        val_rows.extend(rows)

        print(
            f"[VAL] T={threshold:.3f} "
            f"Dice={summary['dice']:.6f} "
            f"IoU={summary['iou']:.6f}"
        )

    best = max(
        summaries,
        key=lambda r: (
            r["dice"],
            -abs(r["threshold"] - BASELINE),
        ),
    )["threshold"]

    save_csv(output / "validation_thresholds.csv", summaries)
    save_csv(output / "validation_per_image.csv", val_rows)

    print(f"[BEST] Threshold: {best:.3f}")

    # 3. Test evaluation after threshold selection
    test = collect_predictions(model, "test", 1)

    before, before_rows = evaluate(test, BASELINE)
    after, after_rows = evaluate(test, best)

    with REFERENCE_CSV.open(encoding="utf-8-sig") as f:
        original = {
            r["filename"]: r for r in csv.DictReader(f)
        }

    if set(original) != {r["filename"] for r in before_rows}:
        raise RuntimeError("Reference CSV filenames mismatch.")

    max_delta = max(
        max(
            abs(r["dice"] - float(original[r["filename"]]["dice"])),
            abs(r["iou"] - float(original[r["filename"]]["iou"])),
        )
        for r in before_rows
    )

    print(f"[TEST] Maximum reference difference: {max_delta:.8f}")

    strict_tolerance = 0.0001
    relaxed_tolerance = 0.0005

    if max_delta > relaxed_tolerance:
        raise RuntimeError(
            f"Test baseline mismatch: {max_delta:.8f}"
    )

    elif max_delta > strict_tolerance:
        reproduction_status = "PASS_WITH_WARNING"
        print(
            "[WARNING] Minor baseline reproduction difference."
        )
        print(f"[WARNING] Maximum difference: {max_delta:.8f}")

    else:
        reproduction_status = "PASS"

    save_csv(
        output / "test_comparison.csv",
        [
            {"setting": "baseline", **before},
            {"setting": "optimized", **after},
        ],
    )

    save_csv(
        output / "test_per_image.csv",
        [{"setting": "baseline", **r} for r in before_rows]
        + [{"setting": "optimized", **r} for r in after_rows],
    )

    save_comparisons(test, best, output)

    result = {
        "device": str(DEVICE),
        "reproduction_status": reproduction_status,
        "strict_tolerance": strict_tolerance,
        "relaxed_tolerance": relaxed_tolerance,
        "selected_threshold": best,
        "validation_baseline_difference": val_delta,
        "test_max_reference_difference": max_delta,
        "baseline": before,
        "optimized": after,
        "dice_change": after["dice"] - before["dice"],
        "iou_change": after["iou"] - before["iou"],
        "fp_change": after["fp"] - before["fp"],
        "fn_change": after["fn"] - before["fn"],
    }

    (output / "summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))
    print(f"[DONE] {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the FCN threshold experiment.")
    parser.add_argument("--overlay-case", action="append", default=[], help="Local Test filename to visualize. Repeat for multiple cases.")
    options = parser.parse_args()
    CASES = frozenset(options.overlay_case)
    main()
