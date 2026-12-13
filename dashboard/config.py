from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def dataset_defaults(root):
    return {
        "DATASET": "Montgomery",
        "SPLIT": "test",
        "EXPECTED_COUNT": 21,
        "SPLIT_FILE": root / "data/splits/test.txt",
        "IMAGE_DIR": root / "data/processed/test/images",
        "GT_DIR": root / "data/processed/test/masks",
        "RESULTS_DIR": root / "results",
        "EVALUATION_DIR": root / "results/evaluation",
        "FCN_THRESHOLD_DIR": root / "results/evaluation/fcn_threshold/threshold_experiment",
        "FCN_TRAINING_METRICS": root / "results/evaluation/fcn_threshold/fcn_metrics.json",
        "VAL_SPLIT_FILE": root / "data/splits/val.txt",
        "VAL_EXPECTED_COUNT": 21,
        "TRAIN_EXPECTED_COUNT": 96,
    }
