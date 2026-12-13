import csv
import json

import numpy as np
import pytest

from dashboard.app import create_app
from evaluation.evaluate import MODELS, main as evaluate
from evaluation.io_utils import save_png


@pytest.fixture
def project(tmp_path):
    config = {"PROJECT_ROOT": tmp_path, "EXPECTED_COUNT": 2, "TESTING": True}
    for folder in ("splits", "processed/test/images", "processed/test/masks"):
        (tmp_path / "data" / folder).mkdir(parents=True)
    (tmp_path / "data/splits/test.txt").write_text("b.png\na.png\n", encoding="utf-8")
    truth = np.zeros((256, 256), np.uint8)
    truth[0, :3] = 255
    for index, name in enumerate(("b.png", "a.png")):
        save_png(tmp_path / "data/processed/test/images" / name,
                 np.full(truth.shape, 50 + index, np.uint8))
        save_png(tmp_path / "data/processed/test/masks" / name, truth)
    return tmp_path, config


def publish(root, model):
    prediction = root / "results" / model / "predictions"
    prediction.mkdir(parents=True)
    for index, name in enumerate(("b.png", "a.png")):
        mask = np.zeros((256, 256), np.uint8)
        if model == "classical" or index == 0:
            mask[0, :3] = 255
        else:
            mask[0, [0, 3]] = 255
        save_png(prediction / name, mask)
    output = root / "results/evaluation" / model
    assert evaluate([
        "--model", model, "--pred-dir", str(prediction), "--output-dir", str(output),
        "--gt-dir", str(root / "data/processed/test/masks"),
        "--image-dir", str(root / "data/processed/test/images"),
        "--split-file", str(root / "data/splits/test.txt"), "--expected-count", "2",
    ]) == 0
    return output


@pytest.mark.parametrize("count", range(4))
def test_model_states(project, count):
    root, config = project
    for model in MODELS[:count]:
        publish(root, model)
    client = create_app(config).test_client()
    page = client.get("/")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Lung Segmentation Analysis" in html
    assert html.count('class="status status-ready"') == count
    assert html.count('class="status status-missing"') == len(MODELS) - count
    assert ("<progress" in html) == bool(count)
    if not count:
        assert "결과 대기 중" in html
        assert 'data-overlay=' not in html
        assert '/api/image/original/b.png' in html
        assert '/api/image/ground_truth/b.png' in html
    status = client.get("/api/status").json
    assert status["image_count"] == 2
    assert status["model_count"] == 3
    assert status["evaluated_model_count"] == count
    assert set(client.get("/api/models").json["models"]) == set(MODELS)
    assert set(client.get("/api/summary").json["models"]) == set(MODELS[:count])
    assert client.get("/api/images").json == {"images": ["b.png", "a.png"]}
    assert client.get("/api/unknown").status_code == 404


def test_sanity_check_is_excluded(project):
    root, config = project
    publish(root, "unet").rename(root / "results/evaluation/sanity_check")
    client = create_app(config).test_client()
    assert client.get("/api/status").json["evaluated_model_count"] == 0
    assert client.get("/api/images/b.png/metrics").json["models"] == {}
    assert client.get("/api/image/sanity_check_error/b.png").status_code == 404
    assert client.get("/api/image/unet_prediction/b.png").status_code == 404


@pytest.mark.parametrize("fault", [
    "json", "column", "count", "filename", "convention", "dataset", "split", "score", "missing",
])
def test_bad_results_are_excluded(project, fault):
    root, config = project
    output = publish(root, "unet")
    summary_path = output / "summary.json"
    if fault == "missing":
        summary_path.unlink()
    elif fault == "json":
        summary_path.write_text("{", encoding="utf-8")
    elif fault in ("column", "filename"):
        csv_path = output / "per_image_metrics.csv"
        with csv_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if fault == "column":
            for row in rows:
                row.pop("iou")
        else:
            rows[0]["filename"] = "outside.png"
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        key, value = {
            "count": ("image_count", 3), "convention": ("metric_convention", {}),
            "dataset": ("dataset", "Shenzhen"), "split": ("split", "train"),
            "score": ("mean_iou", 1.2),
        }[fault]
        summary[key] = value
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    client = create_app(config).test_client()
    status = client.get("/api/status").json
    assert status["models"]["unet"]["state"] == ("incomplete" if fault == "missing" else "invalid")
    assert str(root) not in client.get("/api/status").get_data(as_text=True)
    assert client.get("/api/summary").json["models"] == {}
    assert client.get("/api/image/unet_error/b.png").status_code == 404


@pytest.mark.parametrize("url", [
    "/api/image/arbitrary/a.png",
    "/api/image/original/unknown.png",
    "/api/image/original/a.txt",
    "/api/image/original/../a.png",
    "/api/image/original/%2E%2E%5Ca.png",
    "/api/image/original/%2E%2E%2Fa.png",
    "/api/images/outside.png/metrics",
])
def test_unapproved_image_requests(project, url):
    _, config = project
    assert create_app(config).test_client().get(url).status_code == 404


def test_missing_split_keeps_server_running(project):
    root, config = project
    (root / "data/splits/test.txt").unlink()
    client = create_app(config).test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/status").json["messages"]
    assert client.get("/api/images").json["images"] == []
    assert client.get("/api/image/original/b.png").status_code == 404


def test_case_and_model_selection(project):
    root, config = project
    publish(root, "classical")
    output = publish(root, "unet")
    client = create_app(config).test_client()
    source = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    for kind in ("original", "ground_truth", "unet_prediction", "unet_error",
                 "unet_classification", "unet_overlay"):
        response = client.get(f"/api/image/{kind}/a.png")
        assert response.status_code == 200
        assert response.mimetype == "image/png"
        assert response.headers["Cache-Control"] == "no-store"

    def page(**query):
        response = client.get("/", query_string=query)
        assert response.status_code == 200
        return response.get_data(as_text=True)

    first = page(image="b.png", model="classical")
    assert '/api/image/classical_prediction/b.png' in first
    assert '/api/image/classical_error/b.png' in first
    second = page(image="a.png", model="unet", compare="classical", sort="dice_asc")
    split_status = "제출 분할 목록 일치 확인 · 학습 당시 입력 직접 증빙 미확보"
    assert second.count(split_status) == 2  # Model summary and selected case
    for endpoint in ("/api/status", "/api/models"):
        notice = client.get(endpoint).json["models"]["unet"]["notice"]
        assert notice.startswith(split_status)
        assert "학습 분할 독립성을 확정하려면" in notice
    assert 'class="comparison paired"' in second
    assert '/api/image/unet_prediction/a.png' in second
    assert '/api/image/unet_error/a.png' in second
    assert '/api/image/classical_error/a.png' in second
    assert '/api/image/ground_truth/a.png' in second
    assert "0.4000" in second and "0.2500" in second
    assert second.count('data-overlay="prediction"') == 2
    assert second.count('data-overlay="error"') == 2
    assert 'id="overlay-opacity" type="range" min="0" max="100" value="50"' in second
    failures = page(image="a.png", model="unet", sort="iou_asc").split('id="failures"', 1)[1]
    assert 'aria-current="true"' in failures
    assert "IoU 하위 2장" in failures and "FN이 더 많음" in failures
    assert failures.index(">a.png</a>") < failures.index(">b.png</a>")
    rows = second.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    assert rows.index(">a.png</a>") < rows.index(">b.png</a>")
    assert client.get("/api/images/a.png/metrics").json["models"]["unet"]["fn"] == 2
    assert client.get("/api/images/b.png/metrics").json["models"]["unet"]["dice"] == 1
    assert client.get("/api/image/unet_prediction/a.png").data != client.get(
        "/api/image/classical_prediction/a.png"
    ).data
    assert all(path.read_bytes() == data for path, data in source.items())

    (output / "error_maps/a.png").unlink()
    assert client.get("/api/image/unet_error/a.png").status_code == 404
    missing = page(image="a.png", model="unet")
    assert '데이터 불완전' in missing
    assert '/api/image/unet_error/a.png' not in missing
    assert '/api/image/original/a.png' in missing
