"""Evaluate one model or combine three completed evaluations."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .error_map import render_maps, validate_alpha
from .io_utils import load_png, matched_paths, read_split, save_png
from .metrics import measure_classes, overlap_scores, pixel_classes, validate_mask

MODELS = ("classical", "unet", "fcn")
MAP_FOLDERS = ("error_maps", "classification_maps", "overlays")
IMAGE_FIELDS = ("filename", "model", "dice", "iou", "tp", "fp", "fn", "tn", "total_pixels")
COMPARISON_FIELDS = (
    "model", "image_count", "mean_dice", "std_dice", "mean_iou", "std_iou",
    "pixel_pooled_dice", "pixel_pooled_iou",
)
CONVENTION = {"empty_empty_score": 1.0, "foreground_value": 255}
REPO_ROOT = Path(__file__).resolve().parent.parent


def check_output(path, protected=()):
    resolved = path.resolve()
    for item in (REPO_ROOT / "data", *protected):
        source = item.resolve()
        if resolved == source or source in resolved.parents or resolved in source.parents:
            raise ValueError(f"{path}: output overlaps protected input {item}; choose a separate path")
    # Also protect the named data location when the output itself resolves through a link.
    if (REPO_ROOT / "data") in path.absolute().parents:
        raise ValueError(f"{path}: choose an output location outside data/")
    return resolved


def summarize(rows, model, dataset, split):
    summary = {
        "model": model, "dataset": dataset, "split": split, "image_count": len(rows),
        "metric_convention": CONVENTION,
    }
    for metric in ("dice", "iou"):
        scores = [row[metric] for row in rows]
        summary.update({
            f"mean_{metric}": statistics.mean(scores),
            f"std_{metric}": statistics.pstdev(scores),
            f"min_{metric}": min(scores),
            f"max_{metric}": max(scores),
        })
    totals = {key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "tn")}
    summary.update({f"total_{key}": value for key, value in totals.items()})
    pooled = overlap_scores(totals["tp"], totals["fp"], totals["fn"])
    summary.update({f"pixel_pooled_{key}": value for key, value in pooled.items()})
    return summary


def write_csv(stream, fields, rows):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: format(row[key], ".17f") if isinstance(row[key], float) else row[key]
            for key in fields
        })


def validated_cases(args):
    names = read_split(args.split_file, args.expected_count)
    truths = matched_paths(args.gt_dir, names)
    predictions = matched_paths(args.pred_dir, names)
    images = matched_paths(args.image_dir, names)
    cases = []
    for name, gt_path, pred_path, image_path in zip(names, truths, predictions, images):
        truth = load_png(gt_path, (256, 256))
        prediction = load_png(pred_path, (256, 256))
        validate_mask(truth, str(gt_path))
        validate_mask(prediction, str(pred_path))
        image = load_png(image_path, (256, 256))
        cases.append((name, truth, prediction, image))
    return cases


def evaluate(args):
    validate_alpha(args.alpha)
    output = check_output(
        args.output_dir, (args.gt_dir, args.pred_dir, args.image_dir, args.split_file)
    )
    if output.exists():
        raise FileExistsError(f"{output}: already exists; choose a new output directory")
    print(f"[Evaluation] model={args.model}, dataset={args.dataset}, split={args.split}")
    cases = validated_cases(args)
    print(f"[Input validation] PASS ({len(cases)} images)")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        for folder in MAP_FOLDERS:
            (staged / folder).mkdir(parents=True)

        rows = []
        for name, truth, prediction, image in cases:
            classes = pixel_classes(truth, prediction)
            rows.append({"filename": name, "model": args.model, **measure_classes(classes)})
            for folder, pixels in render_maps(classes, image, args.alpha).items():
                save_png(staged / folder / name, pixels)

        with (staged / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            write_csv(stream, IMAGE_FIELDS, rows)
        summary = summarize(rows, args.model, args.dataset, args.split)
        (staged / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged.rename(output)
    print(f"[Complete] {len(rows)} images scored, three maps per image, CSV and JSON at {output}")


def compare(args):
    root = args.evaluation_dir
    if (root / "model_comparison.csv").is_symlink():
        raise ValueError(f"{root / 'model_comparison.csv'}: comparison output must be a regular path")
    comparison = check_output(
        root / "model_comparison.csv", tuple(root / model for model in MODELS)
    )
    rows = []
    reference = None
    for model in MODELS:
        folder = root / model
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        with (folder / "per_image_metrics.csv").open(encoding="utf-8", newline="") as stream:
            scores = list(csv.DictReader(stream))
        names = [row["filename"] for row in scores]
        if (summary["model"] != model or summary["image_count"] != len(names)
                or not names or len(set(names)) != len(names)
                or any(row["model"] != model for row in scores)):
            raise ValueError(f"{folder}: CSV and summary metadata must match the evaluated model and cases")
        identity = (names, summary["dataset"], summary["split"], summary["metric_convention"])
        if reference is not None and identity != reference:
            raise ValueError(f"{folder}: filename order, dataset, split and metric convention must match")
        reference = identity
        rows.append(summary)

    with TemporaryDirectory(prefix=".comparison-", dir=comparison.parent) as temporary:
        staged = Path(temporary) / comparison.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            write_csv(stream, COMPARISON_FIELDS, rows)
        staged.replace(comparison)
    print(f"[Comparison complete] {comparison}")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    if arguments[:1] == ["compare"]:
        parser.prog += " compare"
        parser.add_argument("--evaluation-dir", type=Path, default=Path("results/evaluation"))
        args = parser.parse_args(arguments[1:])
        action = compare
        label = "compare"
    else:
        parser.epilog = "Use 'compare --help' to combine the three completed model results."
        parser.add_argument("--model", choices=MODELS, required=True)
        parser.add_argument("--pred-dir", type=Path)
        parser.add_argument("--gt-dir", type=Path, default=Path("data/processed/test/masks"))
        parser.add_argument("--image-dir", type=Path, default=Path("data/processed/test/images"))
        parser.add_argument("--split-file", type=Path, default=Path("data/splits/test.txt"))
        parser.add_argument("--output-dir", type=Path)
        parser.add_argument("--expected-count", type=int, default=21)
        parser.add_argument("--alpha", type=float, default=0.45)
        parser.add_argument("--dataset", default="Montgomery")
        parser.add_argument("--split", default="test")
        args = parser.parse_args(arguments)
        args.pred_dir = args.pred_dir or Path("results") / args.model / "predictions"
        args.output_dir = args.output_dir or Path("results/evaluation") / args.model
        action = evaluate
        label = args.model
    try:
        action(args)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"[Error] {label}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
