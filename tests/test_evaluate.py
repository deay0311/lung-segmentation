import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from evaluation.evaluate import MODELS, main
from evaluation.io_utils import save_png


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "한글"
    for name in ("gt", "pred", "image"):
        (root / name).mkdir(parents=True)
    split = root / "test.txt"
    split.write_text("b.png\na.png\n", encoding="utf-8")
    truth = np.zeros((256, 256), np.uint8)
    prediction = truth.copy()
    truth[0, :3] = 255
    prediction[0, [0, 1, 3]] = 255
    for name in ("b.png", "a.png"):
        save_png(root / "gt" / name, truth)
        save_png(root / "pred" / name, prediction if name == "b.png" else truth)
        save_png(root / "image" / name, truth)
    args = [
        "--gt-dir", str(root / "gt"), "--pred-dir", str(root / "pred"),
        "--image-dir", str(root / "image"), "--split-file", str(split),
        "--expected-count", "2",
    ]
    return root, args


def test_cli_and_comparison(dataset):
    root, args = dataset
    inputs = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    output = root / "evaluation"
    command = [sys.executable, "-m", "evaluation.evaluate"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for model in MODELS:
        folder = output / model
        run = subprocess.run(command + [
            "--model", model, "--output-dir", str(folder), *args,
        ], capture_output=True, encoding="utf-8", env=env)
        assert run.returncode == 0, run.stderr
        with (folder / "per_image_metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["filename"] for row in rows] == ["b.png", "a.png"]
        assert float(rows[0]["dice"]) == 4 / 6
        assert float(rows[0]["iou"]) == 0.5
        assert int(rows[0]["total_pixels"]) == 65536
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert summary["image_count"] == 2
        assert summary["mean_dice"] == pytest.approx(5 / 6)
        assert summary["std_dice"] == pytest.approx(1 / 6)
        assert summary["mean_iou"] == 0.75
        assert summary["pixel_pooled_dice"] == 10 / 12
        assert summary["pixel_pooled_iou"] == 5 / 7
        for name in ("error_maps", "classification_maps", "overlays"):
            assert {path.name for path in (folder / name).iterdir()} == {"a.png", "b.png"}

    comparison_args = ["compare", "--evaluation-dir", str(output)]
    run = subprocess.run(command + comparison_args, capture_output=True, encoding="utf-8", env=env)
    assert run.returncode == 0, run.stderr
    comparison = output / "model_comparison.csv"
    with comparison.open(newline="", encoding="utf-8") as stream:
        assert [row["model"] for row in csv.DictReader(stream)] == list(MODELS)
    original = comparison.read_bytes()
    csv_path = output / "fcn" / "per_image_metrics.csv"
    original_csv = csv_path.read_bytes()
    csv_path.write_bytes(original_csv.replace(b"a.png", b"c.png"))
    assert main(comparison_args) == 1
    assert comparison.read_bytes() == original
    csv_path.write_bytes(original_csv)
    assert all(path.read_bytes() == data for path, data in inputs.items())


@pytest.mark.parametrize(("split", "message"), [
    ("a.png\na.png\n", "duplicate"),
    ("a.png\n\nb.png\n", "plain PNG filename"),
    ("../a.png\nb.png\n", "plain PNG filename"),
    ("C:\\a.png\nb.png\n", "plain PNG filename"),
    ("a.png\n", "expected 2"),
    ("A.png\nb.png\n", "required file missing"),
])
def test_invalid_split(dataset, capsys, split, message):
    root, args = dataset
    (root / "test.txt").write_text(split, encoding="utf-8")
    output = root / "out"
    assert main(["--model", "unet", "--output-dir", str(output), *args]) == 1
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("case", ["missing", "corrupt", "color", "size", "nonbinary", "bilevel"])
def test_invalid_last_prediction(dataset, capsys, case):
    root, args = dataset
    path = root / "pred" / "a.png"
    if case == "missing":
        path.unlink()
    elif case == "corrupt":
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    elif case == "bilevel":
        success, encoded = cv2.imencode(
            ".png", np.zeros((256, 256), np.uint8), [cv2.IMWRITE_PNG_BILEVEL, 1]
        )
        assert success
        path.write_bytes(encoded.tobytes())
    else:
        masks = {
            "color": np.zeros((256, 256, 3), np.uint8),
            "size": np.zeros((255, 256), np.uint8),
            "nonbinary": np.ones((256, 256), np.uint8),
        }
        save_png(path, masks[case])
    output = root / "out"
    assert main(["--model", "unet", "--output-dir", str(output), *args]) == 1
    assert "a.png" in capsys.readouterr().err
    assert not output.exists()


def test_existing_output_is_preserved(dataset):
    root, args = dataset
    output = root / "out"
    output.mkdir()
    sentinel = output / "summary.json"
    sentinel.write_bytes(b"previous result")
    assert main(["--model", "unet", "--output-dir", str(output), *args]) == 1
    assert sentinel.read_bytes() == b"previous result"
