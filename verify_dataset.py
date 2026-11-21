
from pathlib import Path
from collections import defaultdict
import csv
import re

import cv2
import numpy as np

PROJECT = Path(
    r"C:\Users\deay0\Documents\ChatGPT\[ 야르한 대환이 ]\lung-segmentation"
)

DATA = PROJECT / "data"
PROCESSED = DATA / "processed"
READINGS = DATA / "MontgomerySet" / "ClinicalReadings"
SPLITS = DATA / "splits"

EXPECTED = {"train": 96, "val": 21, "test": 21}


def read_png(path):
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"파일 읽기 실패: {path}")
    return img


# 1. 분할 목록 검증
split_files = {}
problems = []
owner = {}

for split, expected_count in EXPECTED.items():
    path = SPLITS / f"{split}.txt"
    names = [
        x.strip()
        for x in path.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]

    split_files[split] = names
    print(f"{split}: {len(names)}장")

    if len(names) != expected_count:
        problems.append(f"{split} 개수 불일치")

    if len(set(names)) != len(names):
        problems.append(f"{split} 내부 파일명 중복")

    for name in names:
        if name in owner:
            problems.append(
                f"세트 간 중복: {name} ({owner[name]}, {split})"
            )
        owner[name] = split


# 2. 전처리 이미지와 마스크 검증
print("\n[전처리 검증]")

checked = 0

for split, names in split_files.items():
    image_dir = PROCESSED / split / "images"
    mask_dir = PROCESSED / split / "masks"

    actual_images = {p.name for p in image_dir.glob("*.png")}
    actual_masks = {p.name for p in mask_dir.glob("*.png")}
    expected_names = set(names)

    if actual_images != expected_names:
        problems.append(f"{split} 이미지 파일 목록 불일치")

    if actual_masks != expected_names:
        problems.append(f"{split} 마스크 파일 목록 불일치")

    for name in names:
        try:
            image = read_png(image_dir / name)
            mask = read_png(mask_dir / name)

            if image.shape != (256, 256):
                problems.append(f"이미지 크기 오류: {name}")

            if mask.shape != (256, 256):
                problems.append(f"마스크 크기 오류: {name}")

            values = set(np.unique(mask).tolist())
            if not values.issubset({0, 255}):
                problems.append(f"마스크 픽셀값 오류: {name}")

            if not np.any(mask > 0):
                problems.append(f"빈 폐 마스크: {name}")

            checked += 1

        except Exception as e:
            problems.append(f"{name}: {e}")

print(f"검사한 이미지 쌍: {checked}/138")


# 3. 동일 환자 관계 확인
print("\n[환자 중복 검사]")

if not READINGS.is_dir():
    raise FileNotFoundError(
        f"ClinicalReadings 폴더가 없습니다: {READINGS}"
    )

# 같은 환자로 연결된 영상들을 하나의 그룹으로 묶음
parent = {Path(name).stem: Path(name).stem for name in owner}


def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


# 읽기 자료에 명시된 동일 환자 관계 탐색
links = []
unresolved = []

readings = list(READINGS.rglob("*.txt"))
pattern = re.compile(
    r"MCUCXR_\d+_[01]",
    re.IGNORECASE
)

for file in readings:
    text = file.read_text(
        encoding="utf-8-sig", errors="replace"
    )

    # "same pt as MCUCXR_..." 등의 표현 검색
    for line in text.splitlines():
        if re.search(r"same\s+(?:pt|patient)", line, re.I):
            references = pattern.findall(line)
            current = file.stem

            if not references:
                unresolved.append((file.name, line.strip()))

            for referenced in references:
                if current in parent and referenced in parent:
                    union(current, referenced)
                    links.append((current, referenced))
                else:
                    unresolved.append(
                        (file.name, line.strip())
                    )


groups = defaultdict(list)

for stem in parent:
    groups[find(stem)].append(stem)

repeated_patients = [
    sorted(members)
    for members in groups.values()
    if len(members) > 1
]

print(f"임상 판독문 수: {len(readings)}")
print(f"발견된 동일 환자 관계: {len(links)}건")
print(f"연결 기준 환자 그룹 수: {len(groups)}")

leakages = []

for members in repeated_patients:
    member_splits = {
        owner[stem + ".png"]
        for stem in members
    }

    print(f"\n동일 환자 그룹: {members}")
    print(f"데이터 분할: {sorted(member_splits)}")

    if len(member_splits) > 1:
        leakages.append((members, sorted(member_splits)))

if leakages:
    print("\n[FAIL] 환자 데이터 누수 발견")
    for members, splits in leakages:
        print(members, "->", splits)
else:
    print("\n[PASS] 발견된 동일 환자 관계에서 분할 간 누수 없음")

if unresolved:
    print("\n[주의] 수동 검토가 필요한 판독문")
    for name, line in unresolved:
        print(name, ":", line)


# 4. 최종 검증 결과
print("\n========== 최종 검사 결과 ==========")

print("전처리/분할 오류:", len(problems))
print("환자 누수 그룹:", len(leakages))
print("수동 검토 항목:", len(unresolved))

if problems:
    print("\n오류 상세:")
    for problem in problems:
        print("-", problem)

if not problems and not leakages and not unresolved:
    print("\n[PASS] 자동 검증 항목 통과")
else:
    print("\n[CHECK] 검토 또는 수정 필요")

print("\n주의: 판독문에 기록되지 않은")
print("동일 환자 관계까지 배제한 것은 아닙니다.")
