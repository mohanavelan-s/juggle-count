"""Dedicated small-object YOLO training & ONNX export workflow for JuggleCount AI (class 0: ball)."""

from __future__ import annotations

import argparse
from pathlib import Path

from utils.hardware import detect_hardware


def train(
    data_yaml: str = "models/juggle_balls.yaml",
    base_model: str = "yolo11n.pt",
    epochs: int = 100,
    imgsz: int = 960,
    batch: int = 16,
    device: str = "auto",
    export_onnx: bool = True,
) -> Path | None:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is required for YOLO training. Install with: pip install ultralytics torch torchvision"
        ) from exc

    if device == "auto":
        hw = detect_hardware("auto")
        target_device = "0" if hw.torch_cuda_available else "cpu"
    else:
        target_device = device

    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=target_device,
        project="models/runs",
        name="juggle_ball_detector",
        patience=25,
        cos_lr=True,
        # Augmentations tuned for small fast-moving juggling balls & partial hand occlusion
        hsv_h=0.08,
        hsv_s=0.60,
        hsv_v=0.45,
        degrees=15.0,
        translate=0.12,
        scale=0.50,
        perspective=0.0005,
        fliplr=0.5,
        mosaic=0.85,
        mixup=0.15,
        copy_paste=0.20,
        erasing=0.20,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    target_pt = Path("models") / "juggle_ball_best.pt"
    if best_pt.exists():
        target_pt.write_bytes(best_pt.read_bytes())
        print(f"Saved best custom ball model to {target_pt}")
        if export_onnx:
            best_model = YOLO(str(target_pt))
            onnx_path = best_model.export(format="onnx", imgsz=imgsz, simplify=True)
            print(f"Exported ONNX model to {onnx_path}")
        return target_pt
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for dedicated single-class juggling ball detection")
    parser.add_argument("--data", default="models/juggle_balls.yaml", help="Dataset YAML path")
    parser.add_argument("--model", default="yolo11n.pt", help="Base pretrained YOLO weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960, help="Higher resolution (960/1280) improves small ball recall")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="'auto', CUDA device id ('0'), or 'cpu'")
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()
    train(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        export_onnx=not args.no_onnx,
    )
