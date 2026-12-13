"""Read and cross-check the isolated FCN experiment without running a model."""

import csv
import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from evaluation.io_utils import read_split

from .data_loader import image_path

GRID = tuple(Decimal(value) / 1000 for value in range(400, 601, 25))
BASELINE = Decimal("0.500")
SETTINGS = ("baseline", "optimized")
METRICS = ("dice", "iou", "fp", "fn")
PIXELS = ("tp", "fp", "fn", "tn")
TOLERANCE = 1e-6
EPSILON = 1e-6
DIRECTION_TOLERANCE = 1e-12


def require(condition):
    if not condition:
        raise ValueError("inconsistent FCN data")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def reject_constant(_):
    raise ValueError("non-finite JSON constant")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      object_pairs_hook=unique_object, parse_constant=reject_constant)


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        require(len(columns) == len(set(columns)) and set(fields) <= set(columns))
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows))
    return rows


def number(value, minimum=0, maximum=math.inf):
    require(type(value) in (float, int, str))
    value = float(value)
    require(math.isfinite(value) and minimum <= value <= maximum)
    return value


def count(value, minimum=0):
    require(type(value) in (int, str))
    value = int(value)
    require(value >= minimum)
    return value


def threshold(value):
    require(type(value) in (float, int, str))
    parsed = Decimal(str(value))
    require(parsed.is_finite() and parsed in GRID)
    return parsed


def label(value):
    require(isinstance(value, str) and bool(value.strip()))
    return value


def close(left, right):
    require(abs(left - right) <= TOLERANCE)


def measures(row, per_image=False):
    result = {key: number(row[key], maximum=1) for key in ("dice", "iou")}
    pixels = PIXELS if per_image else ("fp", "fn")
    result.update({key: count(row[key]) for key in pixels})
    if per_image:
        require(sum(result[key] for key in PIXELS) == 65536)
        tp, fp, fn = (result[key] for key in ("tp", "fp", "fn"))
        close(result["dice"], (2 * tp + EPSILON) / (2 * tp + fp + fn + EPSILON))
        close(result["iou"], (tp + EPSILON) / (tp + fp + fn + EPSILON))
    return result


def check_metrics(recorded, expected):
    for key in ("dice", "iou"):
        close(recorded[key], expected[key])
    for key in ("fp", "fn"):
        require(recorded[key] == expected[key])


def load_split_tables(folder, prefix, expected, names):
    """Index rows by threshold (Validation) or setting (Test)."""
    key_field = "threshold" if prefix == "validation" else "setting"
    keys = ("threshold",) if key_field == "threshold" else ("setting", "threshold")
    summary_name = "validation_thresholds.csv" if prefix == "validation" else "test_comparison.csv"
    aggregates = {}
    for row in read_csv(folder / summary_name, (*keys, *METRICS)):
        value = threshold(row["threshold"])
        key = value if key_field == "threshold" else row["setting"]
        require(key in expected and key not in aggregates and value == expected[key])
        aggregates[key] = {"threshold": float(value), **measures(row)}
    require(aggregates.keys() == expected.keys())

    detail = {key: {} for key in expected}
    ground_truth = {}
    allowed = set(names)
    for row in read_csv(folder / f"{prefix}_per_image.csv", (*keys, "filename", "dice", "iou", *PIXELS)):
        value = threshold(row["threshold"])
        key = value if key_field == "threshold" else row["setting"]
        name = row["filename"]
        require(key in detail and value == expected[key] and name in allowed and name not in detail[key])
        metrics = measures(row, per_image=True)
        gt_pixels = metrics["tp"] + metrics["fn"]
        require(ground_truth.setdefault(name, gt_pixels) == gt_pixels)
        detail[key][name] = {"filename": name, **metrics}

    for key, rows in detail.items():
        require(rows.keys() == allowed)
        summary = {field: (mean if field in ("dice", "iou") else sum)(
            row[field] for row in rows.values()) for field in METRICS}
        check_metrics(aggregates[key], summary)
    return aggregates, detail


def difference(baseline, optimized):
    return {"dice": optimized["dice"] - baseline["dice"],
            "iou": optimized["iou"] - baseline["iou"],
            "fp": optimized["fp"] - baseline["fp"],
            "fn": optimized["fn"] - baseline["fn"],
            "errors": optimized["fp"] + optimized["fn"] - baseline["fp"] - baseline["fn"]}


def load_experiment(folder, val_names, test_names):
    recorded = read_json(folder / "summary.json")
    selected = threshold(recorded["selected_threshold"])
    validation, val_images = load_split_tables(
        folder, "validation", dict(zip(GRID, GRID)), val_names
    )
    # Choose using the recorded Validation means, with deterministic ties.
    best = max(GRID, key=lambda value: (validation[value]["dice"], -abs(value - BASELINE), -value))
    require(selected == best)
    test, test_images = load_split_tables(
        folder, "test", dict(zip(SETTINGS, (BASELINE, selected))), test_names
    )
    for setting in SETTINGS:
        item = recorded[setting]
        require(threshold(item["threshold"]) == Decimal(str(test[setting]["threshold"])))
        check_metrics(measures(item), test[setting])
        test[setting]["errors"] = test[setting]["fp"] + test[setting]["fn"]

    delta = difference(test["baseline"], test["optimized"])
    for key in ("dice", "iou"):
        close(number(recorded[f"{key}_change"], -1, 1), delta[key])
    for key in ("fp", "fn"):
        require(type(recorded[f"{key}_change"]) is int and recorded[f"{key}_change"] == delta[key])

    reproducibility = {key: number(recorded[key]) for key in (
        "strict_tolerance", "relaxed_tolerance", "validation_baseline_difference",
        "test_max_reference_difference",
    )}
    strict = reproducibility["strict_tolerance"]
    relaxed = reproducibility["relaxed_tolerance"]
    observed = reproducibility["test_max_reference_difference"]
    require(strict <= relaxed and observed <= relaxed)
    expected_status = "PASS" if observed <= strict else "PASS_WITH_WARNING"
    require(recorded["reproduction_status"] == expected_status)

    joined = []
    for name in sorted(test_names):
        before, after = (test_images[setting][name] for setting in SETTINGS)
        joined.append({"filename": name, "baseline": before, "optimized": after,
                       "delta": difference(before, after)})
    groups = {"improved": 0, "declined": 0, "unchanged": 0}
    for row in joined:
        change = row["delta"]["dice"]
        key = "unchanged" if abs(change) <= DIRECTION_TOLERANCE else (
            "improved" if change > 0 else "declined")
        groups[key] += 1

    return {
        "summary": {"device": label(recorded["device"]), "reproduction_status": expected_status,
                    "selected_threshold": float(selected), "baseline_threshold": float(BASELINE),
                    "validation_count": len(val_names), "test_count": len(test_names),
                    "dice_directions": groups, **reproducibility},
        "validation": [{**validation[key], "delta": difference(validation[BASELINE], validation[key])}
                       for key in GRID],
        "validation_images": [[val_images[key][name] for name in sorted(val_names)] for key in GRID],
        "test": {**test, "delta": delta},
        "test_images": joined,
    }


def load_training(path, config):
    raw = read_json(path)
    epochs = count(raw["epochs"], 1)
    history = []
    for index, row in enumerate(raw["history"], 1):
        require(count(row["epoch"], 1) == index)
        history.append({"epoch": index, "train_loss": number(row["train_loss"]),
                        **{key: number(row[key], maximum=1) for key in ("val_dice", "val_iou")}})
    require(len(history) == epochs)
    best = count(raw["best_epoch"], 1)
    require(best <= epochs)
    best_dice = number(raw["best_val_dice"], maximum=1)
    close(best_dice, history[best - 1]["val_dice"])
    close(best_dice, max(row["val_dice"] for row in history))
    split_check = raw["split_check"]
    require(split_check["passed"] is True)
    for split, field in (("train", "TRAIN_EXPECTED_COUNT"), ("val", "VAL_EXPECTED_COUNT"),
                         ("test", "EXPECTED_COUNT")):
        require(count(split_check["counts"][split]) == config[field])
    augment = raw["options"]["augment"]
    require(type(augment) is bool)
    return {**{key: label(raw[key]) for key in ("tag", "device", "model")},
            "seed": count(raw["seed"]), "epochs": epochs, "best_epoch": best,
            "best_val_dice": best_dice, "augment": augment, "history": history}


def threshold_overlay(folder, filename):
    directory = folder / "overlays"
    try:
        if directory.resolve() != folder.resolve() / "overlays":
            return None
        path = image_path(directory, filename)
        if path is None:
            return None
        data = path.read_bytes()
        if data[12:24] != b"IHDR\x00\x00\x02\x00\x00\x00\x01\x00":
            return None
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is not None and image.shape[:2] == (256, 512):
            return path
    except (OSError, RuntimeError, cv2.error):
        pass
    return None


DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError, csv.Error)


def load_threshold_dashboard(config, test_names):
    result = {"status": "missing", "messages": [], "summary": None, "validation": [],
              "validation_images": [], "test": None, "test_images": [], "overlays": [],
              "training": None, "training_status": "missing"}
    if config["DATASET"] != "Montgomery" or config["SPLIT"] != "test":
        result.update(status="disabled", training_status="disabled")
        result["messages"].append("Montgomery Test 설정에서만 FCN 추가 실험을 확인할 수 있습니다.")
        return result

    folder = Path(config["FCN_THRESHOLD_DIR"])
    try:
        val_names = read_split(Path(config["VAL_SPLIT_FILE"]), config["VAL_EXPECTED_COUNT"])
        require(bool(test_names) and {name.casefold() for name in val_names}.isdisjoint(
            name.casefold() for name in test_names
        ))
        result.update(load_experiment(folder, val_names, test_names))
    except FileNotFoundError:
        result["messages"].append("추가 실험 또는 Validation 목록의 필수 파일이 없습니다.")
    except DATA_ERRORS:
        result["status"] = "error"
        result["messages"].append("추가 실험 파일의 형식 또는 분할·지표 정합성을 확인하세요.")
    else:
        warning = result["summary"]["reproduction_status"] == "PASS_WITH_WARNING"
        result["status"] = "warning" if warning else "ready"
        result["overlays"] = [name for name in sorted(test_names) if threshold_overlay(folder, name)]

    try:
        result["training"] = load_training(Path(config["FCN_TRAINING_METRICS"]), config)
    except FileNotFoundError:
        pass
    except DATA_ERRORS:
        result["training_status"] = "error"
    else:
        result["training_status"] = "ready"
    return result
