"""Fine-tune ball_v2_best.pt on the verified v4 dataset.

Does nothing unless you pass --approve. Does not overwrite models/ or
earlier training runs. Does not read the reserved or test videos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

from batch02_common import (
    GUARDED_KEYS,
    MODEL_V2,
    ROOT,
    V4_DATASET,
    assert_no_test_contamination,
    spec,
)

PROJECT = ROOT / "results" / "ball_training"
RUN_NAME = "ball_v4_real_data"


def _guard(data_yaml: Path) -> None:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"{data_yaml} is missing. Verify frames, then run "
            "python data_prep/batch02_integrate_dataset.py"
        )
    assert_no_test_contamination(data_yaml.read_text(encoding="utf-8"), str(data_yaml))
    if not MODEL_V2.is_file():
        raise FileNotFoundError(MODEL_V2)
    run_dir = PROJECT / RUN_NAME
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists. Training will not overwrite it.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Training stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ball v4 after explicit approval")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Required. Without this flag the script only prints the run and exits.",
    )
    args = parser.parse_args()
    data_yaml = V4_DATASET / "data.yaml"

    print("Prepared training run (not started unless --approve is present)")
    print(f"Checkpoint: {MODEL_V2}")
    print(f"Data: {data_yaml}")
    print("imgsz: 960")
    print("optimizer: AdamW")
    print("lr0: 0.0005")
    print("batch: 4")
    print("epochs: 80")
    print("patience: 20")
    print("device: 0")
    print("workers: 0")
    print(f"Output: {PROJECT / RUN_NAME}")
    print("Existing models are not overwritten.")
    print("Reserved and never read:", ", ".join(spec(key).filename for key in GUARDED_KEYS))

    if not args.approve:
        print("\nTraining was not started. Approve it with:")
        print("python data_prep/train_ball_v4.py --approve")
        sys.exit(0)

    _guard(data_yaml)
    model = YOLO(str(MODEL_V2))
    model.train(
        data=str(data_yaml),
        epochs=80,
        imgsz=960,
        batch=4,
        device=0,
        workers=0,
        patience=20,
        optimizer="AdamW",
        lr0=0.0005,
        project=str(PROJECT),
        name=RUN_NAME,
        exist_ok=False,
        seed=42,
        plots=True,
        pretrained=True,
    )
    print("\nTraining completed.")
    print("Best weights:", PROJECT / RUN_NAME / "weights" / "best.pt")
    print("Compare models with: python data_prep/eval_ball_v4.py --approve")


if __name__ == "__main__":
    main()
