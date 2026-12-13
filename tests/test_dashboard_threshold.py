import csv
import json
from pathlib import Path

import numpy as np
import pytest

from dashboard.app import create_app
from dashboard.config import dataset_defaults
from dashboard.threshold_loader import threshold_overlay
from evaluation.io_utils import save_png


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8-sig")


def image_scores(filename, threshold, fp):
    tp, fn = 100, 3
    return {"filename": filename, "threshold": threshold,
            "dice": (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6),
            "iou": (tp + 1e-6) / (tp + fp + fn + 1e-6),
            "tp": tp, "fp": fp, "fn": fn, "tn": 65536 - tp - fn - fp}


def aggregate(row):
    return {key: row[key] for key in ("threshold", "dice", "iou", "fp", "fn")}


@pytest.fixture
def experiment(tmp_path):
    config = {**dataset_defaults(tmp_path), "PROJECT_ROOT": tmp_path, "TESTING": True,
              "EXPECTED_COUNT": 1, "VAL_EXPECTED_COUNT": 1}
    folder = config["FCN_THRESHOLD_DIR"]
    (folder / "overlays").mkdir(parents=True)
    (tmp_path / "data/splits").mkdir(parents=True)
    config["VAL_SPLIT_FILE"].write_text("val.png\n")
    config["SPLIT_FILE"].write_text("test.png\n")
    scores = [image_scores("val.png", value / 1000, abs(value - 550) // 25)
              for value in range(400, 601, 25)]
    write_csv(folder / "validation_thresholds.csv", [aggregate(row) for row in scores])
    write_csv(folder / "validation_per_image.csv", scores)
    baseline = image_scores("test.png", 0.5, 5)
    optimized = image_scores("test.png", 0.55, 2)
    test_rows = [{"setting": name, **row} for name, row in
                 (("baseline", baseline), ("optimized", optimized))]
    write_csv(folder / "test_per_image.csv", test_rows)
    write_csv(folder / "test_comparison.csv",
              [{"setting": row["setting"], **aggregate(row)} for row in test_rows])
    summary = {
        "selected_threshold": 0.55, "device": "cpu", "reproduction_status": "PASS_WITH_WARNING",
        "strict_tolerance": 0.0001, "relaxed_tolerance": 0.0005,
        "validation_baseline_difference": 0.00001, "test_max_reference_difference": 0.0002,
        "baseline": aggregate(baseline), "optimized": aggregate(optimized),
        **{f"{key}_change": optimized[key] - baseline[key] for key in ("dice", "iou", "fp", "fn")},
    }
    write_json(folder / "summary.json", summary)
    training = {
        "tag": "aug", "seed": 42, "model": "FCN", "device": "fixture GPU",
        "options": {"augment": True}, "split_check": {
            "passed": True, "counts": {"train": 96, "val": 1, "test": 1},
        },
        "epochs": 2, "best_epoch": 2, "best_val_dice": 0.9,
        "history": [{"epoch": 1, "train_loss": 0.7, "val_dice": 0.8, "val_iou": 0.7},
                    {"epoch": 2, "train_loss": 0.6, "val_dice": 0.9, "val_iou": 0.8}],
    }
    write_json(config["FCN_TRAINING_METRICS"], training)
    save_png(folder / "overlays/test.png", np.zeros((256, 512, 3), np.uint8))
    return config, folder, summary, training


def client_for(experiment):
    return create_app(experiment[0]).test_client()


def test_threshold_warning_and_official_api_are_independent(experiment):
    client = client_for(experiment)
    data = client.get("/api/threshold").json
    assert data["status"] == "warning"
    assert data["summary"]["selected_threshold"] == 0.55
    assert len(data["validation"]) == len(data["validation_images"]) == 9
    assert data["test_images"][0]["delta"]["fp"] == -3
    assert data["test"]["delta"]["errors"] == -3
    assert data["training"]["best_epoch"] == 2
    assert data["overlays"] == ["test.png"]
    page = client.get("/threshold")
    assert page.status_code == 200
    assert all(term in page.get_data(as_text=True)
               for term in ("PASS_WITH_WARNING", "0.550", "validation-threshold", "test.png"))
    assert client.get("/api/status").json["evaluated_model_count"] == 0
    assert client.get("/api/summary").json == {"models": {}}
    assert b'href="/threshold"' in client.get("/").data


def test_threshold_ready(experiment):
    _, folder, summary, _ = experiment
    summary.update(reproduction_status="PASS", test_max_reference_difference=0.00001)
    write_json(folder / "summary.json", summary)
    assert client_for(experiment).get("/api/threshold").json["status"] == "ready"


@pytest.mark.parametrize("fault", [
    "missing", "json", "duplicate_json", "column", "duplicate", "val_membership", "overlap",
    "nan", "pixel_total", "pixel_score", "gt_count", "delta", "selection", "aggregate",
    "test_setting", "status",
])
def test_invalid_experiment_isolated(experiment, fault):
    config, folder, summary, _ = experiment
    path = folder / "validation_per_image.csv"
    if fault == "missing":
        path.unlink()
    elif fault in ("json", "duplicate_json"):
        (folder / "summary.json").write_text("{" if fault == "json" else '{"device":"cpu","device":"gpu"}')
    elif fault in ("delta", "selection", "status"):
        key, value = {"delta": ("fp_change", 8), "selection": ("selected_threshold", 0.5),
                      "status": ("reproduction_status", "PASS")}[fault]
        summary[key] = value
        write_json(folder / "summary.json", summary)
    elif fault == "overlap":
        config["VAL_SPLIT_FILE"].write_text("test.png\n")
    elif fault in ("aggregate", "test_setting"):
        path = folder / "test_comparison.csv"
        rows = read_csv(path)
        key, value = ("fp", "999") if fault == "aggregate" else ("setting", "other")
        rows[0][key] = value
        write_csv(path, rows)
    else:
        rows = read_csv(path)
        if fault == "column":
            for row in rows:
                del row["tn"]
        elif fault == "duplicate":
            rows.append(rows[0].copy())
        elif fault == "gt_count":
            changed = image_scores("val.png", float(rows[0]["threshold"]), int(rows[0]["fp"]))
            changed["tp"] += 1
            changed["tn"] -= 1
            tp, fp, fn = changed["tp"], changed["fp"], changed["fn"]
            changed["dice"] = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
            changed["iou"] = (tp + 1e-6) / (tp + fp + fn + 1e-6)
            rows[0] = changed
        else:
            key, value = {
                "val_membership": ("filename", "other.png"), "nan": ("dice", "NaN"),
                "pixel_total": ("tn", "20"), "pixel_score": ("dice", "0.5"),
            }[fault]
            rows[0][key] = value
        write_csv(path, rows)
    client = client_for(experiment)
    payload = client.get("/api/threshold").json
    assert payload["status"] == ("missing" if fault == "missing" else "error")
    assert payload["summary"] is None and payload["validation"] == []
    assert payload["training_status"] == "ready"
    assert client.get("/").status_code == client.get("/threshold").status_code == 200
    assert str(folder) not in str(payload["messages"])


@pytest.mark.parametrize("fault", ["missing", "duplicate_epoch", "best", "counts", "loss"])
def test_training_is_optional_and_validated_independently(experiment, fault):
    config, _, _, training = experiment
    path = config["FCN_TRAINING_METRICS"]
    if fault == "missing":
        path.unlink()
    else:
        if fault == "duplicate_epoch":
            training["history"][1]["epoch"] = 1
        elif fault == "best":
            training["best_epoch"] = 1
        elif fault == "counts":
            training["split_check"]["counts"]["val"] = 4
        else:
            training["history"][0]["train_loss"] = -1
        write_json(path, training)
    payload = client_for(experiment).get("/api/threshold").json
    assert payload["status"] == "warning"
    assert payload["training"] is None
    assert payload["training_status"] == ("missing" if fault == "missing" else "error")


def test_other_dataset_disables_experiment(experiment):
    experiment[0]["DATASET"] = "Shenzhen"
    client = client_for(experiment)
    assert client.get("/api/threshold").json["status"] == "disabled"
    assert client.get("/api/threshold/overlay/test.png").status_code == 404


def test_only_valid_in_split_overlays_are_served(experiment):
    _, folder, _, _ = experiment
    overlay = folder / "overlays/test.png"
    save_png(folder / "overlays/outside.png", np.zeros((256, 512, 3), np.uint8))
    client = client_for(experiment)
    response = client.get("/api/threshold/overlay/test.png")
    assert response.status_code == 200 and response.mimetype == "image/png"
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    for name in ("../test.png", "%2e%2e%5ctest.png", "best_fcn.pth", "outside.png"):
        assert client.get(f"/api/threshold/overlay/{name}").status_code == 404
    save_png(overlay, np.zeros((256, 256), np.uint8))
    assert client.get("/api/threshold/overlay/test.png").status_code == 404
    assert client_for(experiment).get("/api/threshold").json["overlays"] == []


def test_overlay_symlink_escape(experiment, tmp_path):
    _, folder, _, _ = experiment
    target = tmp_path / "test.png"
    overlay = folder / "overlays/test.png"
    overlay.rename(target)
    try:
        overlay.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is disabled on this host")
    assert threshold_overlay(Path(folder), "test.png") is None
    assert client_for(experiment).get("/api/threshold/overlay/test.png").status_code == 404
