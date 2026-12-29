from __future__ import annotations
import argparse
import pathlib
import shutil
import sys


def fine_tune_yolo_pose(
    data_yaml: pathlib.Path,
    out_weights: pathlib.Path,
    init_weights: pathlib.Path = pathlib.Path("weights/yolo11n-pose.pt"),
    epochs: int = 40,
    imgsz: int = 960,
    batch_size: int = 8,
    device: str = "0",
    freeze: int = 10,
    project: pathlib.Path = pathlib.Path("out/yolo_pose_runs"),
    name: str = "badminton_pose_ft",
) -> pathlib.Path:
    """Fine-tune YOLO11-Pose on custom court player keypoint dataset (recommended: Kaggle T4 GPU)."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing YOLO-Pose dataset YAML: {data_yaml}")
    if not init_weights.exists():
        raise FileNotFoundError(f"Missing base YOLO-Pose weights: {init_weights}")

    from ultralytics import YOLO

    model = YOLO(str(init_weights))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        freeze=freeze,
        project=str(project),
        name=name,
        exist_ok=True,
        patience=12,
        degrees=3.0,
        fliplr=0.5,
        mosaic=0.5,
    )
    best_pt = project / name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Ultralytics training finished without producing {best_pt}")
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_weights)
    return out_weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11-Pose on annotated badminton player keypoints (recommended: GPU).")
    parser.add_argument("--data-yaml", required=True, help="Ultralytics pose dataset YAML path")
    parser.add_argument("--init-weights", default="weights/yolo11n-pose.pt")
    parser.add_argument("--out-weights", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device id (e.g. '0') or 'cpu'")
    parser.add_argument("--freeze", type=int, default=10, help="Number of backbone layers to freeze")
    parser.add_argument("--project", default="out/yolo_pose_runs")
    parser.add_argument("--name", default="badminton_pose_ft")
    args = parser.parse_args()

    out = fine_tune_yolo_pose(
        pathlib.Path(args.data_yaml),
        pathlib.Path(args.out_weights),
        init_weights=pathlib.Path(args.init_weights),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        device=args.device,
        freeze=args.freeze,
        project=pathlib.Path(args.project),
        name=args.name,
    )
    print(f"Saved fine-tuned YOLO11-Pose weights: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
