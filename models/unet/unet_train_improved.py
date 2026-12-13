
import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. Loss Function: BCE + Dice Loss
# ============================================================

def dice_loss(logits, targets, smooth=1.0):
    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.view(-1)
    targets = targets.view(-1)

    intersection = (probabilities * targets).sum()

    dice = (2.0 * intersection + smooth) / (
        probabilities.sum() + targets.sum() + smooth
    )

    return 1.0 - dice


def combined_loss(logits, targets):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets
    )

    dice = dice_loss(logits, targets)

    return bce + dice


# ============================================================
# 2. 기본 설정
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data"

SPLIT_DIR = DATA_DIR / "splits"

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"

# 개선 모델 전용 체크포인트
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_unet_improved.pth"

# 개선 모델 전용 예측 결과 폴더
RESULT_DIR = PROJECT_DIR / "results" / "unet_improved" / "predictions"


# 학습 설정
BATCH_SIZE = 1
EPOCHS = 50
LEARNING_RATE = 1e-4
THRESHOLD = 0.5

# CPU 사용
DEVICE = torch.device("cpu")




# ============================================================
# 3. U-Net 모델 정의
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.out_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.dec1(d1)

        return self.out_conv(d1)


# ============================================================
# 4. 데이터셋 클래스
# ============================================================

class LungDataset(Dataset):
    def __init__(self, split_file):
        split_path = SPLIT_DIR / split_file

        if not split_path.exists():
            raise FileNotFoundError(
                f"Split 파일을 찾을 수 없습니다: {split_path}"
            )

        with open(split_path, "r", encoding="utf-8") as f:
            self.image_names = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if not self.image_names:
            raise ValueError(
                f"데이터 목록이 비어 있습니다: {split_file}"
            )

        split_name = Path(split_file).stem

        self.image_dir = DATA_DIR / "processed" / split_name / "images"
        self.mask_dir = DATA_DIR / "processed" / split_name / "masks"

        for name in self.image_names:
            if not (self.image_dir / name).exists():
                raise FileNotFoundError(
                    f"이미지 파일 없음: {self.image_dir / name}"
                )

            if not (self.mask_dir / name).exists():
                raise FileNotFoundError(
                    f"마스크 파일 없음: {self.mask_dir / name}"
                )

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]

        image = Image.open(
            self.image_dir / name
        ).convert("L")

        mask = Image.open(
            self.mask_dir / name
        ).convert("L")

        image = np.array(
            image, dtype=np.float32
        ) / 255.0

        mask = np.array(
            mask, dtype=np.float32
        ) / 255.0

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask, name


# ============================================================
# 5. Dice 계산
# ============================================================

def calculate_dice(pred, target):
    pred = (
        torch.sigmoid(pred) >= THRESHOLD
    ).float()

    intersection = (
        pred * target
    ).sum(dim=(1, 2, 3))

    union = (
        pred.sum(dim=(1, 2, 3))
        + target.sum(dim=(1, 2, 3))
    )

    dice = (
        2.0 * intersection + 1e-7
    ) / (union + 1e-7)

    return dice.mean().item()


# ============================================================
# 6. 학습 함수
# ============================================================

def train_model(model, train_loader, val_loader):

    criterion = combined_loss

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0

    for epoch in range(EPOCHS):

        start_time = time.time()

        # -------------------------
        # Training
        # -------------------------

        model.train()

        train_loss = 0.0

        for images, masks, _ in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # -------------------------
        # Validation
        # -------------------------

        model.eval()

        val_loss = 0.0
        val_dice = 0.0

        with torch.no_grad():

            for images, masks, _ in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, masks)

                val_loss += loss.item()

                val_dice += calculate_dice(
                    outputs, masks
                )

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        # -------------------------
        # 최고 Validation Dice 모델 저장
        # -------------------------

        if val_dice > best_dice:

            best_dice = val_dice

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_dice": best_dice
                },
                CHECKPOINT_PATH
            )

            print("최고 성능 모델 저장 완료!")

    print("\n학습 완료")
    print(f"최고 Validation Dice: {best_dice:.4f}")


# ============================================================
# 7. Test 데이터 예측
# ============================================================

def predict_test(model, test_loader):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"학습된 모델 파일이 없습니다: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nTest 데이터 예측 시작")

    with torch.no_grad():

        for images, _, names in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs)

            predictions = (
                probabilities >= THRESHOLD
            ).float()

            predictions = predictions.cpu().numpy()

            for i, name in enumerate(names):

                mask = (
                    predictions[i, 0] * 255
                ).astype(np.uint8)

                save_path = RESULT_DIR / name

                Image.fromarray(
                    mask, mode="L"
                ).save(save_path)

                print("저장:", save_path)

    print("\nTest 예측 완료!")
    print("저장 위치:", RESULT_DIR)


# ============================================================
# 8. 전체 실행
# ============================================================

def main():
    global CHECKPOINT_DIR, CHECKPOINT_PATH, RESULT_DIR
    parser = argparse.ArgumentParser(description="Train the submitted U-Net in a new local run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run = args.run_dir.resolve()
    if run.is_relative_to(root):
        parser.error("Choose a new run directory outside the repository.")
    if run.exists():
        parser.error("The run directory already exists.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    CHECKPOINT_DIR = run / "checkpoints"
    CHECKPOINT_PATH = CHECKPOINT_DIR / "best_unet_improved.pth"
    RESULT_DIR = run / "predictions"
    CHECKPOINT_DIR.mkdir(parents=True)
    RESULT_DIR.mkdir()

    print("\n========== 데이터 로딩 ==========")

    train_dataset = LungDataset("train.txt")
    val_dataset = LungDataset("val.txt")
    test_dataset = LungDataset("test.txt")

    print("Train 데이터:", len(train_dataset))
    print("Validation 데이터:", len(val_dataset))
    print("Test 데이터:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\n========== U-Net 모델 생성 ==========")

    model = UNet().to(DEVICE)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"모델 파라미터 수: {parameters:,}")

    print("\n========== 개선 모델 학습 ==========")

    train_model(
        model,
        train_loader,
        val_loader
    )

    print("\n========== 개선 모델 Test 예측 ==========")

    predict_test(
        model,
        test_loader
    )


if __name__ == "__main__":
    main()
