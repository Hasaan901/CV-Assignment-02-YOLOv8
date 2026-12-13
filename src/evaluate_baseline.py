"""Evaluate original COCO-pretrained YOLOv8n baseline on VisDrone2019-DET test-dev."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from eval_utils import (
    COCO_TO_SHARED,
    SEED,
    SHARED_CLASSES,
    VISDRONE_TO_SHARED,
    evaluate_shared_categories,
    load_yolo_gt_boxes,
    select_device,
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PALETTE = [
    (239, 68, 68),    # person - red
    (16, 185, 129),   # bicycle - emerald
    (59, 130, 246),   # car - blue
    (245, 158, 11),   # motorcycle - amber
    (168, 85, 247),   # bus - purple
    (6, 182, 212),    # truck - cyan
]


def select_representative_test_images(per_image_csv: Path, dataset_dir: Path, out_json: Path, num_samples: int = 8) -> list[str]:
    """Select diverse test images (crowded, small objects, vehicles, pedestrians) for qualitative comparison."""
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    df = pd.read_csv(per_image_csv)
    # Pick high small-object count, crowded scenes, and moderate scenes deterministically
    crowded = df.sort_values("gt_count", ascending=False).head(30)["image"].tolist()
    small_heavy = df[df["gt_small_count"] >= 15].sort_values("gt_small_count", ascending=False).head(30)["image"].tolist()
    moderate = df[(df["gt_count"] >= 15) & (df["gt_count"] <= 40)].sample(n=min(10, len(df)), random_state=SEED)["image"].tolist()

    selected = []
    for cand_list, quota in [(crowded, 3), (small_heavy, 3), (moderate, 2)]:
        added = 0
        for name in cand_list:
            if name not in selected:
                selected.append(name)
                added += 1
            if added >= quota:
                break
    selected = selected[:num_samples]
    out_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return selected


def draw_boxes_bgr(
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    confs: np.ndarray | None,
    names: dict[int, str],
) -> np.ndarray:
    """Draw clean, readable bounding boxes and labels onto an image."""
    canvas = img_bgr.copy()
    for idx, (box, cls_id) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = map(int, box)
        c = PALETTE[int(cls_id) % len(PALETTE)]
        bgr = (c[2], c[1], c[0])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        label = names.get(int(cls_id), str(cls_id))
        if confs is not None:
            label = f"{label} {confs[idx]:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        y_text = max(y1 - 4, th + 4)
        cv2.rectangle(canvas, (x1, y_text - th - 4), (x1 + tw + 4, y_text + 2), bgr, -1)
        cv2.putText(canvas, label, (x1 + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_baseline_and_gt_samples(
    model_path: str,
    dataset_dir: Path,
    selected_images: list[str],
    gt_dir: Path,
    baseline_dir: Path,
    device: str,
    imgsz: int = 640,
    conf_vis: float = 0.25,
) -> None:
    """Save ground-truth and baseline detection images for selected test samples."""
    gt_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)

    for name in selected_images:
        img_path = dataset_dir / "images" / "test" / name
        lbl_path = dataset_dir / "labels" / "test" / f"{img_path.stem}.txt"
        img_bgr = cv2.imread(str(img_path))
        ih, iw = img_bgr.shape[:2]

        # Ground truth (shared categories for apples-to-apples visual comparison)
        gt_boxes, gt_cls, _ = load_yolo_gt_boxes(lbl_path, iw, ih, VISDRONE_TO_SHARED)
        gt_vis = draw_boxes_bgr(img_bgr, gt_boxes, gt_cls, None, SHARED_CLASSES)
        cv2.imwrite(str(gt_dir / name), gt_vis)

        # Baseline predictions (mapped COCO -> Shared)
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_vis, iou=0.65, max_det=300, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            raw_xyxy = res.boxes.xyxy.cpu().numpy()
            raw_conf = res.boxes.conf.cpu().numpy()
            raw_cls = res.boxes.cls.cpu().numpy().astype(np.int64)
            mask = np.array([int(c) in COCO_TO_SHARED for c in raw_cls], dtype=bool)
            p_boxes = raw_xyxy[mask]
            p_conf = raw_conf[mask]
            p_cls = np.array([COCO_TO_SHARED[int(c)] for c in raw_cls[mask]], dtype=np.int64)
        else:
            p_boxes = np.zeros((0, 4))
            p_conf = np.zeros((0,))
            p_cls = np.zeros((0,), dtype=np.int64)

        base_vis = draw_boxes_bgr(img_bgr, p_boxes, p_cls, p_conf, SHARED_CLASSES)
        cv2.imwrite(str(baseline_dir / name), base_vis)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained YOLOv8n baseline on VisDrone test-dev.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    cfg = yaml.safe_load((project_dir / "configs" / "training_config.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((project_dir / "configs" / "data.yaml").read_text(encoding="utf-8"))
    dataset_dir = Path(data_cfg["path"]).resolve()

    device = select_device()
    print(f"[INFO] Evaluating Baseline ({args.weights}) on device={device}")

    eval_cfg = cfg["evaluation"]
    eval_dir = project_dir / "results" / "baseline_eval"
    summary = evaluate_shared_categories(
        model_path=args.weights,
        dataset_dir=dataset_dir,
        pred_class_map=COCO_TO_SHARED,
        gt_class_map=VISDRONE_TO_SHARED,
        device=device,
        save_dir=eval_dir,
        model_label="baseline",
        imgsz=eval_cfg["imgsz"],
        batch_size=eval_cfg["batch_size"],
        conf_eval=eval_cfg["conf_eval"],
        iou_nms=eval_cfg["iou_nms"],
        max_det=eval_cfg["max_det"],
    )

    # Save flat baseline_metrics.csv
    b_row = {
        "model": "Baseline YOLOv8n (COCO Pretrained)",
        "eval_scope": "Shared 6 Categories (VisDrone test-dev)",
        "num_test_images": summary["num_test_images"],
        "imgsz": summary["imgsz"],
        "precision": summary["precision"],
        "recall": summary["recall"],
        "mAP@0.5": summary["mAP50"],
        "mAP@0.5:0.95": summary["mAP50_95"],
        "small_precision": summary["small_object_metrics"]["precision"],
        "small_recall": summary["small_object_metrics"]["recall"],
        "small_mAP@0.5": summary["small_object_metrics"]["mAP50"],
        "small_mAP@0.5:0.95": summary["small_object_metrics"]["mAP50_95"],
        "med_large_mAP@0.5": summary["medium_large_object_metrics"]["mAP50"],
        "inference_ms_b1": summary["speed"]["batch1_inference_ms"],
        "fps_b1": summary["speed"]["batch1_fps"],
        f"inference_ms_b{eval_cfg['batch_size']}": summary["speed"][f"batch{eval_cfg['batch_size']}_inference_ms"],
        f"fps_b{eval_cfg['batch_size']}": summary["speed"][f"batch{eval_cfg['batch_size']}_fps"],
        "mean_conf_25": summary["mean_conf_25"],
        "total_detections_conf25": summary["total_detections_conf25"],
    }
    pd.DataFrame([b_row]).to_csv(project_dir / "results" / "baseline_metrics.csv", index=False)

    # Select and render qualitative sample images
    sample_json = project_dir / "results" / "selected_sample_images.json"
    selected = select_representative_test_images(
        eval_dir / "baseline_per_image_summary.csv",
        dataset_dir,
        sample_json,
        num_samples=8,
    )
    render_baseline_and_gt_samples(
        model_path=args.weights,
        dataset_dir=dataset_dir,
        selected_images=selected,
        gt_dir=project_dir / "results" / "detection_samples" / "ground_truth",
        baseline_dir=project_dir / "results" / "detection_samples" / "baseline",
        device=device,
        imgsz=eval_cfg["imgsz"],
        conf_vis=eval_cfg["conf_vis"],
    )

    print("\n=== BASELINE EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
