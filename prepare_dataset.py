"""Prepare Montgomery CXR 256x256 dataset from fixed, patient-safe split lists.

This script NEVER creates or reshuffles splits. It reads images and left/right masks
from data/MontgomerySet and uses data/splits/{train,val,test}.txt.

Usage:
    python prepare_dataset.py --check-existing
    python prepare_dataset.py                  # only if data/processed is absent
    python prepare_dataset.py --output data/processed_rebuilt

After generation, run `python verify_final_dataset.py` against data/processed.
Requires numpy and opencv-python.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(f"[FAIL] 패키지 누락: {exc}. pip install numpy opencv-python")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCE = DATA / "MontgomerySet"
IMAGE_DIR = SOURCE / "CXR_png"
LEFT_DIR = SOURCE / "ManualMask" / "leftMask"
RIGHT_DIR = SOURCE / "ManualMask" / "rightMask"
SPLITS_DIR = DATA / "splits"
EXPECTED = {"train": 96, "val": 21, "test": 21}
SIZE = 256
FILENAME = re.compile(r"MCUCXR_\d+_[01]\.png", re.I)
KNOWN_PATIENT_GROUPS = [
    ["MCUCXR_0162_1.png", "MCUCXR_0166_1.png", "MCUCXR_0170_1.png"],
    ["MCUCXR_0113_1.png", "MCUCXR_0117_1.png"],
]


def read_gray(path: Path) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"파일이 없습니다: {path}")
    arr = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"8-bit Grayscale PNG가 아닙니다: {path}")
    return image


def save_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"PNG 인코딩 실패: {path}")
    encoded.tofile(str(path))


def letterbox(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Exactly matches the previously validated preprocessing implementation.
    h, w = image.shape
    if mask.shape != (h, w):
        raise ValueError(f"X선과 마스크 해상도 불일치: {image.shape}, {mask.shape}")
    scale = min(SIZE / w, SIZE / h)
    new_w = min(SIZE, max(1, round(w * scale)))
    new_h = min(SIZE, max(1, round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    top = (SIZE - new_h) // 2
    left = (SIZE - new_w) // 2
    out_image = np.zeros((SIZE, SIZE), dtype=np.uint8)
    out_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    out_image[top:top + new_h, left:left + new_w] = resized_image
    out_mask[top:top + new_h, left:left + new_w] = np.where(
        resized_mask > 0, 255, 0
    ).astype(np.uint8)
    return out_image, out_mask


def collect_splits() -> dict[str, list[str]]:
    all_names: list[str] = []
    splits: dict[str, list[str]] = {}
    for split, count in EXPECTED.items():
        path = SPLITS_DIR / f"{split}.txt"
        filenames = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        if len(filenames) != count or len(set(filenames)) != count:
            raise ValueError(f"{path}: 기대 {count}장, 실제 {len(filenames)}장 또는 중복")
        if any(not FILENAME.fullmatch(name) or Path(name).name != name for name in filenames):
            raise ValueError(f"{path}: 허용되지 않은 파일명 포함")
        splits[split] = filenames
        all_names.extend(filenames)
    if len(all_names) != 138 or len(set(all_names)) != 138:
        raise ValueError("세 분할 간 파일명 중복 또는 총 138장 불일치")

    for folder in (IMAGE_DIR, LEFT_DIR, RIGHT_DIR):
        if not folder.is_dir():
            raise ValueError(f"원본 폴더 없음: {folder}")
        actual = {p.name for p in folder.glob("*.png")}
        if actual != set(all_names):
            missing = sorted(set(all_names) - actual)
            extra = sorted(actual - set(all_names))
            raise ValueError(f"원본/분할 파일명 불일치 ({folder}): 누락={missing[:5]}, 초과={extra[:5]}")

    manifest = SPLITS_DIR / "split_manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"filename", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("manifest에 filename, split 열이 없음")
        pairs = [(r["filename"].strip(), r["split"].strip()) for r in reader]
    expected_pairs = {(name, split) for split, items in splits.items() for name in items}
    if len(pairs) != 138 or set(pairs) != expected_pairs:
        raise ValueError("split_manifest.csv가 분할 TXT와 일치하지 않습니다")

    owner = {name: split for split, items in splits.items() for name in items}
    for group in KNOWN_PATIENT_GROUPS:
        if len({owner.get(name) for name in group}) != 1:
            raise ValueError(f"알려진 동일 환자 그룹이 여러 분할에 존재: {group}")
    return splits


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-existing", action="store_true", help="기존 processed와 예상 결과를 픽셀 단위 비교; 파일 쓰기 없음")
    parser.add_argument("--output", type=Path, default=DATA / "processed", help="생성 폴더. 기본: data/processed")
    args = parser.parse_args()
    target = args.output if args.output.is_absolute() else ROOT / args.output
    try:
        splits = collect_splits()
        if args.check_existing:
            if not target.is_dir():
                raise ValueError(f"비교할 전처리 폴더가 없음: {target}")
        elif target.exists():
            raise ValueError(f"출력 폴더가 이미 존재하여 덮어쓰지 않습니다: {target}\n기존 결과 확인: --check-existing\n별도 재생성: --output data/processed_rebuilt")

        # Build and validate ALL pairs before creating the output directory.
        prepared: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for split, names in splits.items():
            prepared[split] = {}
            for name in names:
                image = read_gray(IMAGE_DIR / name)
                left = read_gray(LEFT_DIR / name)
                right = read_gray(RIGHT_DIR / name)
                if image.shape != left.shape or image.shape != right.shape:
                    raise ValueError(f"좌우 마스크 해상도 불일치: {name}")
                if not np.any(left > 0) or not np.any(right > 0):
                    raise ValueError(f"빈 좌측 또는 우측 마스크: {name}")
                merged = np.where((left > 0) | (right > 0), 255, 0).astype(np.uint8)
                if not np.any(merged):
                    raise ValueError(f"빈 병합 마스크: {name}")
                prepared[split][name] = letterbox(image, merged)
            print(f"[준비] {split}: {len(names)}쌍", flush=True)

        if args.check_existing:
            for split, entries in prepared.items():
                for kind, index in (("images", 0), ("masks", 1)):
                    folder = target / split / kind
                    actual = {p.name for p in folder.glob("*.png")}
                    if actual != set(entries):
                        raise ValueError(f"저장된 {split}/{kind} 파일 목록 불일치")
                    for name, result in entries.items():
                        stored = read_gray(folder / name)
                        if not np.array_equal(stored, result[index]):
                            raise ValueError(f"픽셀 불일치: {split}/{kind}/{name}")
            print("\n[PASS] 현재 data/processed 138쌍과 고정 분할 기반 재현 결과가 픽셀 단위로 동일합니다.")
        else:
            # Create only after source validation. Never delete or replace existing data.
            target.mkdir(parents=True, exist_ok=False)
            for split, entries in prepared.items():
                for name, (image, mask) in entries.items():
                    for kind, content in (("images", image), ("masks", mask)):
                        folder = target / split / kind
                        folder.mkdir(parents=True, exist_ok=True)
                        save_png(folder / name, content)
            print(f"\n[PASS] 고정 분할을 적용해 138쌍 저장 완료: {target}")
        print("[안내] 공식 최종 검증: python verify_final_dataset.py")
        return 0
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run())
