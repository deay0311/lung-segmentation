"""Read the published evaluation artifacts and validate dashboard inputs."""

import csv
import json
from pathlib import Path

from evaluation.evaluate import CONVENTION, IMAGE_FIELDS, MODELS
from evaluation.io_utils import read_split

MODEL_LABELS = {"classical": "Classical", "unet": "U-Net", "fcn": "FCN"}
UNET_SPLIT_NOTICE = (
    "제출 분할 목록 일치 확인 · 학습 당시 입력 직접 증빙 미확보. "
    "공통 평가 기준 대표는 baseline이며, 공식 비교에서 학습 분할 독립성을 확정하려면 "
    "두 실행의 실제 사용 목록과 입력을 체크포인트에 연결하는 증빙이 필요합니다."
)
MAP_DIRS = {"error": "error_maps", "overlay": "overlays", "classification": "classification_maps"}
COUNTS = ("tp", "fp", "fn", "tn")
SCORES = tuple(
    f"{prefix}_{metric}"
    for prefix in ("mean", "std", "min", "max", "pixel_pooled")
    for metric in ("dice", "iou")
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def check_score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("invalid score")


def load_evaluation(folder, model, names, dataset, split):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (
        summary["model"] != model or summary["dataset"] != dataset or summary["split"] != split
        or type(summary["image_count"]) is not int or summary["image_count"] != len(names)
        or summary["metric_convention"] != CONVENTION
    ):
        raise ValueError("evaluation metadata mismatch")
    for field in SCORES:
        check_score(summary[field])
    for key in COUNTS:
        value = summary[f"total_{key}"]
        if type(value) is not int or value < 0:
            raise ValueError("invalid total count")

    rows = {}
    with (folder / "per_image_metrics.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames is None or not set(IMAGE_FIELDS) <= set(reader.fieldnames):
            raise ValueError("missing CSV columns")
        for row in reader:
            name = row["filename"]
            if name in rows or row["model"] != model or None in row:
                raise ValueError("invalid CSV row")
            scores = {key: float(row[key]) for key in ("dice", "iou")}
            for score in scores.values():
                check_score(score)
            counts = {key: int(row[key]) for key in (*COUNTS, "total_pixels")}
            if (min(counts.values()) < 0 or counts["total_pixels"] <= 0
                    or sum(counts[key] for key in COUNTS) != counts["total_pixels"]):
                raise ValueError("invalid pixel counts")
            rows[name] = {"filename": name, "model": model, **scores, **counts}
    if rows.keys() != set(names):
        raise ValueError("test list mismatch")
    if any(summary[f"total_{key}"] != sum(row[key] for row in rows.values()) for key in COUNTS):
        raise ValueError("summary pixel counts mismatch")

    public_fields = ("model", "dataset", "split", "image_count", "metric_convention", *SCORES)
    return {**{key: summary[key] for key in public_fields},
            **{f"total_{key}": summary[f"total_{key}"] for key in COUNTS}}, rows


def image_path(directory, filename):
    if filename is None or Path(filename).suffix.lower() != ".png":
        return None
    candidate = directory / filename
    try:
        resolved = candidate.resolve(strict=True)
        if resolved.parent != directory.resolve(strict=True) or resolved.name != filename:
            return None
        if not resolved.is_file():
            return None
        with resolved.open("rb") as stream:
            if stream.read(8) == PNG_SIGNATURE:
                return resolved
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def load_dashboard(config):
    messages = []
    try:
        names = read_split(Path(config["SPLIT_FILE"]), config["EXPECTED_COUNT"])
    except (OSError, ValueError):
        names = []
        messages.append("테스트 목록을 읽을 수 없거나 파일명·개수가 올바르지 않습니다.")

    directories = {kind: Path(config[key]) for kind, key in (
        ("original", "IMAGE_DIR"), ("ground_truth", "GT_DIR")
    )}
    for kind, label in (("original", "원본 X선"), ("ground_truth", "정답 마스크")):
        directory = directories[kind]
        if not directory.is_dir():
            messages.append(f"{label} 폴더가 없습니다.")
        elif any(image_path(directory, name) is None for name in names):
            messages.append(f"일부 {label} 파일을 읽을 수 없습니다.")

    model_info, summaries, metrics = {}, {}, {}
    for model in MODELS:
        folder = Path(config["EVALUATION_DIR"]) / model
        prediction = Path(config["RESULTS_DIR"]) / model / "predictions"
        directories[f"{model}_prediction"] = prediction
        directories.update({f"{model}_{kind}": folder / name for kind, name in MAP_DIRS.items()})
        prediction_count = sum(image_path(prediction, name) is not None for name in names)

        state = "missing"
        message = "결과 없음 — 모델 예측 및 평가가 아직 준비되지 않았습니다."
        if prediction_count:
            message = "결과 없음 — 모델 평가가 아직 준비되지 않았습니다."
        if folder.exists():
            if not names:
                state, message = "incomplete", "데이터 불완전 — 테스트 목록을 확인하세요."
            else:
                try:
                    summaries[model], metrics[model] = load_evaluation(
                        folder, model, names, config["DATASET"], config["SPLIT"]
                    )
                    state, message = "ready", "평가 사용 가능"
                except FileNotFoundError:
                    state, message = "incomplete", "데이터 불완전 — 평가 CSV 또는 JSON이 없습니다."
                except (OSError, ValueError, KeyError, TypeError, csv.Error):
                    state, message = "invalid", "평가 결과 오류 — 형식 또는 테스트 목록을 확인하세요."
        model_info[model] = {"label": MODEL_LABELS[model], "state": state,
                             "message": message, "prediction_count": prediction_count}
        if model == "unet" and state == "ready":
            model_info[model]["notice"] = UNET_SPLIT_NOTICE

    return {
        "names": names, "messages": messages, "directories": directories,
        "models": model_info, "summaries": summaries, "metrics": metrics,
    }
