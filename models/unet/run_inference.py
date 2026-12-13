"""Run a submitted checkpoint on the repository's official Montgomery split."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.evaluate import check_output
from evaluation.io_utils import load_png, matched_paths, read_split, save_png
from .unet_model import UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    names = read_split(root / "data/splits" / f"{args.split}.txt", 21)
    paths = matched_paths(root / "data/processed" / args.split / "images", names)
    output = check_output(args.output_dir, (args.checkpoint,))
    if output.exists():
        raise FileExistsError(f"{output}: choose a new prediction directory")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "predictions"
        staged.mkdir()
        with torch.no_grad():
            for path in paths:
                image = torch.from_numpy(load_png(path, (256, 256))).float() / 255.0
                logits = model(image[None, None])
                mask = (torch.sigmoid(logits[0, 0]) >= 0.5).to(torch.uint8) * 255
                save_png(staged / path.name, mask.numpy())
        staged.rename(output)
    print(f"{args.split}: {len(paths)} predictions, checkpoint epoch {checkpoint['epoch']}")


if __name__ == "__main__":
    main()
