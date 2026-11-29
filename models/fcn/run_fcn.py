import os
import csv
import json
import time
import shutil
import random
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import fcn_resnet50, FCN_ResNet50_Weights


# 현재 파일(models/fcn/run_fcn.py) 기준으로 최상위 루트(lung-segmentation/) 경로 자동 탐색
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LungDataset(Dataset):
    def __init__(self, split_dir, augment=False):
        self.img_dir = Path(split_dir) / "images"
        self.mask_dir = Path(split_dir) / "masks"
        self.augment = augment
        self.filenames = sorted(
            [f for f in os.listdir(self.img_dir) if f.lower().endswith(".png")]
        )

    def __len__(self):
        return len(self.filenames)

    def _apply_augmentation(self, img, mask):
        # 흉부 X선의 해부학적 비대칭성(심장 좌측 위치)을 보존하기 위해 좌우 반전은 제외
        # 1. 미세 회전 (-10도 ~ +10도) - 이미지와 마스크 동일 적용
        if random.random() < 0.5:
            angle = random.uniform(-10.0, 10.0)
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
            mask = mask.rotate(angle, resample=Image.NEAREST, fillcolor=0)

        # 2. 밝기/대비 미세 조절 - 원본 X선 이미지에만 적용 (마스크 제외)
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.1))

        return img, mask

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = self.img_dir / fname
        mask_path = self.mask_dir / fname

        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            img, mask = self._apply_augmentation(img, mask)

        # 팀 공통 데이터 규약: 0~1 스케일 정규화 후 3채널 복제 (3, 256, 256)
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_3ch = np.stack([img_np, img_np, img_np], axis=0)

        # 마스크 (0 또는 255) -> 0.0 또는 1.0 이진 텐서 (1, 256, 256)
        mask_np = (np.array(mask, dtype=np.float32) > 127.0).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)

        return torch.from_numpy(img_3ch), mask_tensor, fname


class ImageNetNormWrapper(nn.Module):
    """팀 합의 시 선택적으로 사용할 수 있는 ImageNet 정규화 래퍼 (Dataset 규약 유지)"""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x_norm = (x - self.mean) / self.std
        return self.model(x_norm)


def build_pretrained_fcn(use_imagenet_norm=False):
    weights = FCN_ResNet50_Weights.DEFAULT
    model = fcn_resnet50(weights=weights)

    # 기존 21개 클래스 출력층을 폐 분할용 1채널(이진 분류) 출력층으로 교체
    model.classifier[4] = nn.Conv2d(512, 1, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, 1, kernel_size=1)

    if use_imagenet_norm:
        return ImageNetNormWrapper(model)
    return model


def dice_loss_fn(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    dice = (2.0 * intersection + eps) / (probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + eps)
    return 1.0 - dice.mean()


EXPECTED_SPLIT_COUNTS = {"train": 96, "val": 21, "test": 21}


def read_split_list(path):
    """data/splits/*.txt 에서 파일명을 읽는다. 확장자(.png) 유무와 관계없이 비교하도록 stem만 사용."""
    if not Path(path).exists():
        raise SystemExit(f"[오류] 분할 목록 파일이 없습니다: {path}")
    names = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            names.append(Path(text).stem)
    return names


def list_pngs(directory):
    if not Path(directory).exists():
        raise SystemExit(f"[오류] 폴더가 없습니다: {directory}")
    return [Path(f).stem for f in os.listdir(directory) if f.lower().endswith(".png")]


def verify_splits(data_root, splits_dir):
    """학습 시작 전, data/processed 의 split 이 data/splits 고정 목록과 일치하는지 검사한다."""
    problems = []
    split_sets = {}

    for name, expected in EXPECTED_SPLIT_COUNTS.items():
        listed = read_split_list(Path(splits_dir) / f"{name}.txt")
        images = list_pngs(Path(data_root) / name / "images")
        masks = list_pngs(Path(data_root) / name / "masks")

        if len(listed) != len(set(listed)):
            problems.append(f"{name}: 분할 목록에 중복 파일명이 있습니다.")
        if len(listed) != expected:
            problems.append(f"{name}: 분할 목록 {len(listed)}장 (기대 {expected}장)")

        listed_set, image_set, mask_set = set(listed), set(images), set(masks)
        if listed_set != image_set:
            only_list = sorted(listed_set - image_set)[:5]
            only_dir = sorted(image_set - listed_set)[:5]
            problems.append(f"{name}: 목록과 images 폴더가 다릅니다. 목록에만 있음={only_list}, 폴더에만 있음={only_dir}")
        if image_set != mask_set:
            problems.append(f"{name}: images 와 masks 파일명이 일치하지 않습니다.")

        split_sets[name] = listed_set

    names = list(split_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_sets[names[i]] & split_sets[names[j]]
            if overlap:
                problems.append(f"{names[i]}/{names[j]} 사이에 겹치는 파일이 있습니다: {sorted(overlap)[:5]}")

    if problems:
        msg = "\n".join(f"  - {p}" for p in problems)
        raise SystemExit(f"[오류] 데이터 분할 검증 실패:\n{msg}")

    counts = {k: len(v) for k, v in split_sets.items()}
    print(f"[검증] 데이터 분할이 data/splits 고정 목록과 일치합니다. (Train {counts['train']}, Val {counts['val']}, Test {counts['test']}, 겹침 없음)")
    return counts


def compute_batch_metrics(probs, targets, threshold=0.5, eps=1e-6):
    preds = (probs >= threshold).float()
    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    pred_sum = preds_flat.sum(dim=1)
    target_sum = targets_flat.sum(dim=1)
    union = pred_sum + target_sum - intersection

    dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (union + eps)

    return dice.cpu().tolist(), iou.cpu().tolist()


def evaluate(model, loader, device):
    model.eval()
    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        for images, masks, _ in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)["out"]
            probs = torch.sigmoid(outputs)

            batch_dice, batch_iou = compute_batch_metrics(probs, masks)
            dice_scores.extend(batch_dice)
            iou_scores.extend(batch_iou)

    return float(np.mean(dice_scores)), float(np.mean(iou_scores))


def parse_args():
    parser = argparse.ArgumentParser(description="FCN Lung Segmentation Training & Evaluation")
    parser.add_argument("--tag", type=str, default="baseline", help="실험 결과 폴더 이름 (예: baseline, aug, dice)")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드 (기본값: 42)")
    parser.add_argument("--epochs", type=int, default=50, help="학습 Epoch 수")
    parser.add_argument("--batch-size", type=int, default=8, help="배치 크기")
    parser.add_argument("--lr", type=float, default=1e-4, help="학습률 (Learning Rate)")
    parser.add_argument("--aug", action="store_true", help="학습 데이터 증강(회전, 밝기/대비) 적용 여부")
    parser.add_argument("--dice-loss", action="store_true", help="BCE + Dice 결합 손실함수 사용 여부")
    parser.add_argument("--imagenet-norm", action="store_true", help="ImageNet 정규화 래퍼 적용 여부")
    parser.add_argument("--overwrite", action="store_true", help="같은 --tag 의 기존 결과(예측 PNG 등)를 덮어쓰기 허용")
    parser.add_argument("--submit", action="store_true", help="이 결과를 팀 공통 제출 경로(results/fcn/)로 복사 (이 옵션을 줄 때만 갱신)")
    return parser.parse_args()


def sync_to_official_dir(result_dir, official_dir, expected_count):
    new_preds = list((result_dir / "predictions").glob("*.png"))
    if len(new_preds) != expected_count:
        raise SystemExit(f"[오류] 예측 PNG가 {len(new_preds)}장입니다(기대 {expected_count}장). 공통 제출 경로를 갱신하지 않았습니다.")

    official_pred_dir = official_dir / "predictions"
    os.makedirs(official_pred_dir, exist_ok=True)

    for old_file in official_pred_dir.glob("*.png"):
        old_file.unlink()

    for png_file in (result_dir / "predictions").glob("*.png"):
        shutil.copy2(png_file, official_pred_dir / png_file.name)

    for fname in ["best_fcn.pth", "fcn_metrics.json", "fcn_per_image.csv"]:
        src = result_dir / fname
        if src.exists():
            shutil.copy2(src, official_dir / fname)


def main():
    args = parse_args()
    set_seed(args.seed)

    # 실험 태그별 결과 폴더 (results/fcn/<tag>/)
    data_root = PROJECT_ROOT / "data" / "processed"
    official_dir = PROJECT_ROOT / "results" / "fcn"
    result_dir = official_dir / args.tag
    pred_dir = result_dir / "predictions"

    # 기존 결과 보호: 같은 --tag 에 예측 PNG가 이미 있으면 --overwrite 없이는 중단 (학습 전에 확인)
    existing_preds = list(pred_dir.glob("*.png")) if pred_dir.exists() else []
    if existing_preds and not args.overwrite:
        raise SystemExit(
            f"[중단] {pred_dir} 에 예측 PNG {len(existing_preds)}장이 이미 있습니다. "
            f"덮어쓰려면 --overwrite 를 추가하거나, 다른 --tag 를 사용하세요."
        )
    os.makedirs(pred_dir, exist_ok=True)
    for old_file in existing_preds:
        old_file.unlink()

    best_ckpt_path = result_dir / "best_fcn.pth"
    metrics_path = result_dir / "fcn_metrics.json"
    per_image_csv_path = result_dir / "fcn_per_image.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 실험 태그: {args.tag} | 시드: {args.seed} | 저장 경로: {result_dir}")
    print(f"[INFO] 옵션 설정: aug={args.aug}, dice_loss={args.dice_loss}, imagenet_norm={args.imagenet_norm}")
    print(f"[INFO] 사용 장치: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU 모델: {torch.cuda.get_device_name(0)}")

    # 학습 전 데이터 분할 검증 (data/splits 고정 목록과 data/processed 일치 여부)
    split_counts = verify_splits(data_root, PROJECT_ROOT / "data" / "splits")

    # 데이터셋 및 데이터로더 준비 (검증/테스트는 절대 증강 미적용)
    train_dataset = LungDataset(data_root / "train", augment=args.aug)
    val_dataset = LungDataset(data_root / "val", augment=False)
    test_dataset = LungDataset(data_root / "test", augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    print(f"[INFO] 데이터 개수 - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # 사전학습 FCN 모델 생성
    model = build_pretrained_fcn(use_imagenet_norm=args.imagenet_norm).to(device)

    bce_criterion = nn.BCEWithLogitsLoss()

    def calc_loss(logits, targets):
        loss = bce_criterion(logits, targets)
        if args.dice_loss:
            loss = 0.5 * loss + 0.5 * dice_loss_fn(logits, targets)
        return loss

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_dice = -1.0
    best_epoch = 0
    history = []

    print("\n[INFO] FCN 모델 학습 시작...")
    train_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for images, masks, _ in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            loss = calc_loss(outputs["out"], masks)
            if "aux" in outputs:
                loss = loss + 0.4 * calc_loss(outputs["aux"], masks)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_dataset)
        val_dice, val_iou = evaluate(model, val_loader, device)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_dice": round(val_dice, 6),
            "val_iou": round(val_iou, 6),
        })

        saved_msg = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)
            saved_msg = "  <-- [Best Model 저장]"

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Val IoU: {val_iou:.4f}{saved_msg}"
        )

    total_train_sec = time.time() - train_start_time
    print(f"\n[INFO] 학습 완료! 소요 시간: {total_train_sec:.1f}초 (최고 Val Dice: {best_val_dice:.4f} @ Epoch {best_epoch})")

    # 최고 성능 모델 로드 후 공정 비교를 위해 학습용 aux head 제거
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    base_fcn = model.model if isinstance(model, ImageNetNormWrapper) else model
    base_fcn.aux_classifier = None
    model.eval()

    # aux head 제외 후 실제 추론 기준 파라미터 수 산출
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # GPU 워밍업 (추론 시간 측정 전 10회 사전 실행)
    dummy_input = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

    per_image_records = []
    inference_times_ms = []

    with torch.no_grad():
        for images, masks, fnames in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            # 측정 범위: 모델 forward + sigmoid + 임계값(0.5) 이진 마스크 생성까지
            # (이미지 로딩/전처리, GPU 전송, 파일 저장은 제외)
            outputs = model(images)["out"]
            probs = torch.sigmoid(outputs)
            pred_mask = probs >= 0.5

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            inference_times_ms.append((t1 - t0) * 1000.0)

            batch_dice, batch_iou = compute_batch_metrics(probs, masks)
            dice_val = batch_dice[0]
            iou_val = batch_iou[0]

            per_image_records.append({
                "filename": fnames[0],
                "dice": round(dice_val, 6),
                "iou": round(iou_val, 6),
            })

            # 예측 마스크 저장 (256x256 단일 채널 uint8 PNG, 배경 0 / 폐 255)
            pred_bin = pred_mask[0, 0].cpu().numpy().astype(np.uint8) * 255
            save_path = pred_dir / fnames[0]
            Image.fromarray(pred_bin).save(save_path)

    # 이미지별 성적표 CSV 저장 (성공/실패 사례 선별용)
    with open(per_image_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "dice", "iou"])
        writer.writeheader()
        writer.writerows(per_image_records)

    dice_arr = np.array([r["dice"] for r in per_image_records])
    iou_arr = np.array([r["iou"] for r in per_image_records])

    test_mean_dice = float(np.mean(dice_arr))
    test_std_dice = float(np.std(dice_arr))
    test_mean_iou = float(np.mean(iou_arr))
    test_std_iou = float(np.std(iou_arr))
    avg_infer_ms = float(np.mean(inference_times_ms))

    summary = {
        "tag": args.tag,
        "seed": args.seed,
        "model": "FCN-ResNet50 (Pretrained, aux head excluded at inference)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "options": {
            "augment": args.aug,
            "dice_loss": args.dice_loss,
            "imagenet_norm": args.imagenet_norm,
        },
        "split_check": {"passed": True, "counts": split_counts},
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "best_epoch": best_epoch,
        "best_val_dice": round(best_val_dice, 6),
        "test_dice_mean": round(test_mean_dice, 6),
        "test_dice_std": round(test_std_dice, 6),
        "test_iou_mean": round(test_mean_iou, 6),
        "test_iou_std": round(test_std_iou, 6),
        "avg_inference_time_ms": round(avg_infer_ms, 3),
        "inference_timing_note": "Batch size 1; model forward + sigmoid + threshold(0.5) to binary mask, after CUDA sync. Excludes file I/O, image loading/preprocessing, host-to-device transfer, and model loading.",
        "total_params_without_aux": total_params,
        "trainable_params_without_aux": trainable_params,
        "train_time_sec": round(total_train_sec, 2),
        "history": history,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 팀 공통 제출 경로(results/fcn/)는 --submit 을 줄 때만 갱신한다.
    synced = False
    if args.submit:
        sync_to_official_dir(result_dir, official_dir, expected_count=len(test_dataset))
        synced = True

    print("\n================ [최종 Test 평가 결과] ================")
    print(f"실험 태그       : {args.tag} (seed={args.seed})")
    print(f"Test Dice       : {test_mean_dice:.4f} ± {test_std_dice:.4f}")
    print(f"Test IoU        : {test_mean_iou:.4f} ± {test_std_iou:.4f}")
    print(f"평균 추론 시간  : {avg_infer_ms:.2f} ms / 이미지 1장 (forward+이진화 기준)")
    print(f"총 파라미터 수  : {total_params:,}개 (aux head 제외)")
    print(f"예측 마스크     : {pred_dir} ({len(test_dataset)}장 저장 완료)")
    print(f"이미지별 점수   : {per_image_csv_path}")
    print(f"성능 지표 JSON  : {metrics_path}")
    if synced:
        print(f"팀 규약 동기화  : {official_dir / 'predictions'} (공통 평가 코드 호환 완료)")
    print("=======================================================")


if __name__ == "__main__":
    main()