
import argparse
from pathlib import Path
import time
import torch
import numpy as np
from PIL import Image

from models.unet.unet_model import UNet

def main():
    parser = argparse.ArgumentParser(description="Time the submitted U-Net Improved checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    # 경로 및 설정
    PROJECT_DIR = Path(__file__).resolve().parents[2]

    TEST_LIST = PROJECT_DIR / "data" / "splits" / "test.txt"
    IMAGE_DIR = PROJECT_DIR / "data" / "processed" / "test" / "images"
    CHECKPOINT_PATH = args.checkpoint

    DEVICE = torch.device("cpu")
    torch.set_num_threads(2)

    # 모델 불러오기
    model = UNet(in_channels=1, out_channels=1).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 테스트 이미지 목록
    filenames = [
        name.strip()
        for name in TEST_LIST.read_text(encoding="utf-8").splitlines()
        if name.strip()
    ]

    if len(filenames) != 21:
        raise ValueError(f"Test 이미지 개수 오류: {len(filenames)}장")

    # 이미지 로딩 및 텐서 변환
    def load_image(filename):
        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(f"이미지 없음: {image_path}")

        image = Image.open(image_path).convert("L")
        image = np.array(image, dtype=np.float32) / 255.0

        image_tensor = (
            torch.from_numpy(image)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(DEVICE)
        )

        return image_tensor


    # 추론 시간 측정
    times = []

    print("========== 개선 U-Net 추론 시간 측정 ==========")

    with torch.no_grad():

        # 첫 번째 이미지로 워밍업 (측정에서 제외)
        warmup_tensor = load_image(filenames[0])
        _ = model(warmup_tensor)

        for filename in filenames:
            image_tensor = load_image(filename)

            start = time.perf_counter()
            _ = model(image_tensor)
            elapsed = time.perf_counter() - start

            times.append(elapsed)

            print(
                f"{filename} | "
                f"추론 시간: {elapsed:.4f}초"
            )


    # 최종 결과
    mean_time = np.mean(times)
    total_time = np.sum(times)

    print("\n========== 개선 모델 최종 결과 ==========")
    print(f"측정 이미지 수: {len(times)}")
    print(f"평균 추론 시간: {mean_time:.4f}초")
    print(f"총 추론 시간: {total_time:.4f}초")


if __name__ == "__main__":
    main()
