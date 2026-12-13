"""Montgomery CXR 최종 데이터 검증 (읽기 전용).

실행: python verify_final_dataset.py
프로젝트 루트에 이 파일을 저장하면 위치를 자동 인식합니다.
필요 패키지: numpy, opencv-python
중간 병합 폴더 없이 원본 좌우 마스크로 직접 검증합니다.
성공 exit 0 / 실패 exit 1
"""

from __future__ import annotations

from patient_groups import load_patient_groups

import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    print(f"[FAIL] 필수 패키지가 없습니다: {exc}")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
ORIGINALS = DATA / "MontgomerySet" / "CXR_png"
LEFT_MASKS = DATA / "MontgomerySet" / "ManualMask" / "leftMask"
RIGHT_MASKS = DATA / "MontgomerySet" / "ManualMask" / "rightMask"
READINGS = DATA / "MontgomerySet" / "ClinicalReadings"
TARGET = {"train": 96, "val": 21, "test": 21}
SIZE = 256

REF_PATTERN = re.compile(r"MCUCXR_\d+_[01]", re.I)
SAME_PATIENT_PATTERN = re.compile(r"\bsame\s+(?:pt\.?|patient)\b", re.I)

errors: list[str] = []
warnings: list[str] = []


def fail(message: str) -> None:
    errors.append(message)
    print(f"[FAIL] {message}")


def check(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def read_image(path: Path) -> np.ndarray:
    binary = np.fromfile(str(path), dtype=np.uint8)
    result = cv2.imdecode(binary, cv2.IMREAD_UNCHANGED)
    if result is None:
        raise ValueError("PNG 디코딩 실패")
    return result


def letterbox_pair(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """prepare_dataset.py와 같은 256x256 변환을 재현."""
    h, w = image.shape
    if mask.shape != (h, w):
        raise ValueError("원본 X선과 병합 마스크의 해상도가 다름")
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


def read_split(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def run() -> int:
    print("=== Montgomery CXR 최종 데이터 검증 (읽기 전용) ===")
    print("프로젝트:", ROOT)
    for folder in [PROCESSED, SPLITS, ORIGINALS, LEFT_MASKS, RIGHT_MASKS, READINGS]:
        if not folder.is_dir():
            fail(f"필수 폴더 없음: {folder}")
    if errors:
        return finish()

    # 1. 분할 목록 및 대응 확인
    partitions: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for split, expected in TARGET.items():
        txt = SPLITS / f"{split}.txt"
        if not txt.is_file():
            fail(f"분할 목록 없음: {txt}")
            continue
        names = read_split(txt)
        partitions[split] = names
        print(f"[분할] {split}: {len(names)}/{expected}장")
        check(len(names) == expected, f"{split} 데이터 개수 불일치")
        check(len(names) == len(set(names)), f"{split} 내부 파일명 중복")
        for name in names:
            if not re.fullmatch(r"MCUCXR_\d+_[01]\.png", name, re.I):
                fail(f"예상하지 못한 파일명: {name}")
            if name in owner:
                fail(f"서로 다른 분할에 같은 파일명 존재: {name} ({owner[name]}, {split})")
            owner[name] = split

    check(len(owner) == 138, f"분할 합집합 {len(owner)}장 (기대 138장)")
    original_names = {p.name for p in ORIGINALS.glob("*.png")}
    left_names = {p.name for p in LEFT_MASKS.glob("*.png")}
    right_names = {p.name for p in RIGHT_MASKS.glob("*.png")}
    check(len(original_names) == 138, f"원본 PNG {len(original_names)}장 (기대 138장)")
    check(len(left_names) == 138, f"좌측 마스크 PNG {len(left_names)}장 (기대 138장)")
    check(len(right_names) == 138, f"우측 마스크 PNG {len(right_names)}장 (기대 138장)")
    check(set(owner) == original_names, "분할 목록과 원본 PNG 이름 불일치")
    check(set(owner) == left_names, "분할 목록과 좌측 마스크 PNG 이름 불일치")
    check(set(owner) == right_names, "분할 목록과 우측 마스크 PNG 이름 불일치")

    # 2. CSV와 분할 목록 일치 여부
    manifest_path = SPLITS / "split_manifest.csv"
    if not manifest_path.is_file():
        fail("split_manifest.csv 없음")
    else:
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if not {"filename", "split"}.issubset(fields):
                fail("분할 CSV 필수 열(filename, split) 없음")
            else:
                rows = list(reader)
                pairs = [(r["filename"].strip(), r["split"].strip()) for r in rows]
                expected_pairs = {(name, split) for split, names in partitions.items() for name in names}
                check(len(rows) == 138, f"분할 CSV 행 수 {len(rows)} (기대 138)")
                check(len(pairs) == len(set(pairs)), "분할 CSV 중복 행 존재")
                check(set(pairs) == expected_pairs, "CSV와 TXT 분할 목록 불일치")

    # 3. 전처리 파일 검증 및 동일 변환 재현
    checked = 0
    source_hashes: dict[str, list[str]] = defaultdict(list)
    for split, names in partitions.items():
        image_dir = PROCESSED / split / "images"
        mask_dir = PROCESSED / split / "masks"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            fail(f"{split} 이미지 또는 마스크 폴더 없음")
            continue
        check({p.name for p in image_dir.glob("*.png")} == set(names), f"{split} 이미지 폴더와 분할 목록 불일치")
        check({p.name for p in mask_dir.glob("*.png")} == set(names), f"{split} 마스크 폴더와 분할 목록 불일치")
        for name in names:
            try:
                img = read_image(image_dir / name)
                mask = read_image(mask_dir / name)
                original = read_image(ORIGINALS / name)
                left_mask = read_image(LEFT_MASKS / name)
                right_mask = read_image(RIGHT_MASKS / name)
                if any(x.ndim != 2 for x in [img, mask, original, left_mask, right_mask]):
                    fail(f"Grayscale 1채널이 아닌 이미지: {name}")
                    continue
                if img.shape != (SIZE, SIZE) or mask.shape != (SIZE, SIZE):
                    fail(f"256x256 크기 오류: {name} / {img.shape} / {mask.shape}")
                    continue
                if img.dtype != np.uint8 or mask.dtype != np.uint8:
                    fail(f"전처리 PNG가 uint8이 아님: {name}")
                    continue
                if not np.isin(mask, [0, 255]).all():
                    fail(f"0/255 이진 마스크가 아님: {name}")
                    continue
                if not np.any(mask == 255):
                    fail(f"비어 있는 마스크: {name}")
                    continue
                if any(x.dtype != np.uint8 for x in (original, left_mask, right_mask)):
                    fail(f"원본 영상 또는 좌우 마스크가 uint8이 아님: {name}")
                    continue
                if left_mask.shape != original.shape or right_mask.shape != original.shape:
                    fail(f"원본 X선과 좌우 마스크 해상도 불일치: {name}")
                    continue
                if not np.any(left_mask > 0) or not np.any(right_mask > 0):
                    fail(f"빈 좌측 또는 우측 마스크: {name}")
                    continue
                merged_mask = np.where(
                    (left_mask > 0) | (right_mask > 0), 255, 0
                ).astype(np.uint8)
                expected_img, expected_mask = letterbox_pair(original, merged_mask)
                if not np.array_equal(img, expected_img):
                    fail(f"원본과 Letterbox 전처리 결과 불일치: {name}")
                if not np.array_equal(mask, expected_mask):
                    fail(f"좌우 마스크 병합 후 전처리 결과 불일치: {name}")
                source_hashes[hashlib.sha256((ORIGINALS / name).read_bytes()).hexdigest()].append(name)
                checked += 1
            except Exception as exc:
                fail(f"{split}/{name} 검사 실패: {exc}")
    print(f"[영상 검사] 읽기·형식 검사 완료: {checked}/138쌍")
    check(checked == 138, "전체 138쌍을 검증하지 못함")
    for files in source_hashes.values():
        if len(files) > 1:
            fail(f"완전히 동일한 원본 PNG 파일 발견: {files}")

    # 4. 환자 그룹 분석: 검증된 그룹 + 판독문상의 명시적 연결
    stems = {Path(name).stem for name in owner}
    parents = {stem: stem for stem in stems}

    def find(x: str) -> str:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def join(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[rb] = ra

    try:
        known_groups = load_patient_groups(DATA / "private" / "patient_groups.json")
    except ValueError as error:
        fail(str(error))
        return finish()
    for group in known_groups:
        if not set(group).issubset(stems):
            fail(f"기존 확인된 환자 그룹의 파일 누락: {group}")
        else:
            for stem in group[1:]:
                join(group[0], stem)

    reading_files = sorted(READINGS.rglob("*.txt"))
    check(len(reading_files) == 138, f"임상 판독문 {len(reading_files)}개 (기대 138)")
    unparsed: list[tuple[str, str]] = []
    links = 0
    for path in reading_files:
        current = path.stem
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        for line in text.splitlines():
            if not SAME_PATIENT_PATTERN.search(line):
                continue
            refs = set(REF_PATTERN.findall(line))
            if not refs:
                unparsed.append((path.name, line.strip()))
                continue
            for ref in refs:
                if current in stems and ref in stems:
                    join(current, ref)
                    links += 1
                else:
                    unparsed.append((path.name, line.strip()))
    if unparsed:
        for name, line in unparsed[:10]:
            fail(f"판독문 동일 환자 관계 수동 확인 필요: {name} / {line[:160]}")
        if len(unparsed) > 10:
            fail(f"추가 수동 검토 항목: {len(unparsed)-10}건")

    groups: dict[str, list[str]] = defaultdict(list)
    for stem in sorted(stems):
        groups[find(stem)].append(stem)
    repeated = [members for members in groups.values() if len(members) > 1]
    leakage_count = 0
    print(f"[환자 검사] 판독문 {len(reading_files)}개 / 연결 {links}건 / 그룹 {len(groups)}개")
    for members in repeated:
        split_values = {owner[f"{stem}.png"] for stem in members}
        print(f"  동일 환자 그룹: {members} -> {sorted(split_values)}")
        if len(split_values) != 1:
            leakage_count += 1
            fail(f"환자 누수 발견: {members} -> {sorted(split_values)}")
    print(f"[환자 검사] 확인된 누수 그룹: {leakage_count}")
    # 알려지지 않은 비식별 환자 관계까지 부재를 증명하지는 못함
    return finish()


def finish() -> int:
    print("\n========== 최종 검증 결과 ==========")
    print(f"오류: {len(errors)}건")
    if errors:
        print("[FAIL] 공유 전 수정 필요")
        return 1
    print("[PASS] 확인 가능한 자동 검증 항목 모두 통과")
    print("주의: 판독문에 명시되지 않은 환자 관계는 검증 범위 밖입니다.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
