"""RF-DETR fine-tuning pipeline for single-class 'ball' detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, List

import cv2

from utils.hardware import detect_hardware


def convert_yolo_split_to_coco(
    yolo_root: Path = Path("data/juggle_dataset"),
    coco_root: Path = Path("data/juggle_dataset_coco"),
) -> Path:
    """Convert session-split YOLO labels into RF-DETR COCO JSON format."""
    if coco_root.exists():
        shutil.rmtree(coco_root)
    split_map = {"train": "train", "val": "valid", "test": "test"}
    for y_split, c_split in split_map.items():
        img_src = yolo_root / "images" / y_split
        lbl_src = yolo_root / "labels" / y_split
        if not img_src.exists():
            continue

        out_split = coco_root / c_split
        out_split.mkdir(parents=True, exist_ok=True)
        images_json: List[Dict[str, object]] = []
        annotations_json: List[Dict[str, object]] = []
        ann_id = 1

        img_files = sorted(list(img_src.glob("*.jpg")) + list(img_src.glob("*.jpeg")) + list(img_src.glob("*.png")))
        for img_id, img_path in enumerate(img_files, start=1):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            shutil.copy2(img_path, out_split / img_path.name)
            images_json.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})

            lbl_path = lbl_src / f"{img_path.stem}.txt"
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, cx, cy, bw, bh = [float(v) for v in parts]
                    abs_w = bw * w
                    abs_h = bh * h
                    x1 = (cx - 0.5 * bw) * w
                    y1 = (cy - 0.5 * bh) * h
                    annotations_json.append(
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": 0,
                            "bbox": [round(x1, 2), round(y1, 2), round(abs_w, 2), round(abs_h, 2)],
                            "area": round(abs_w * abs_h, 2),
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1

        coco_payload = {
            "images": images_json,
            "annotations": annotations_json,
            "categories": [{"id": 0, "name": "ball", "supercategory": "object"}],
        }
        (out_split / "_annotations.coco.json").write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    return coco_root


def train_rfdetr(
    yolo_dataset_dir: str = "data/juggle_dataset",
    variant: str = "nano",
    epochs: int = 50,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 1e-4,
    resolution: int = 560,
    device: str = "auto",
    pretrain_weights: str | None = None,
) -> Path | None:
    import rfdetr  # type: ignore

    hw = detect_hardware("auto") if device == "auto" else None
    target_device = ("cuda" if hw and hw.torch_cuda_available else "cpu") if device == "auto" else device

    coco_dir = convert_yolo_split_to_coco(Path(yolo_dataset_dir), Path("data/juggle_dataset_coco"))
    cls_map = {
        "nano": rfdetr.RFDETRNano,
        "small": rfdetr.RFDETRSmall,
        "base": rfdetr.RFDETRBase,
    }
    model_cls = cls_map.get(variant.lower(), rfdetr.RFDETRNano)
    kwargs: Dict[str, object] = {"device": target_device}
    if pretrain_weights and Path(pretrain_weights).exists():
        kwargs["pretrain_weights"] = str(pretrain_weights)
        kwargs["num_classes"] = 1
    model = model_cls(**kwargs)

    out_dir = Path("models/runs/rfdetr_ball")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train(
        dataset_dir=str(coco_dir),
        output_dir=str(out_dir),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        resolution=resolution,
        class_names=["ball"],
        early_stopping=True,
        early_stopping_patience=12,
    )

    for cand_name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        ckpt = out_dir / cand_name
        if ckpt.exists():
            dest = Path("models/juggle_ball_rfdetr.pth")
            dest.write_bytes(ckpt.read_bytes())
            print(f"Saved best RF-DETR checkpoint to {dest}")
            return dest
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune RF-DETR for single-class juggling ball detection")
    parser.add_argument("--yolo-dir", default="data/juggle_dataset")
    parser.add_argument("--variant", choices=["nano", "small", "base"], default="nano")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=560)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrain", default=None, help="Optional warm-start checkpoint path")
    args = parser.parse_args()
    train_rfdetr(
        yolo_dataset_dir=args.yolo_dir,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        resolution=args.resolution,
        device=args.device,
        pretrain_weights=args.pretrain,
    )
