"""Evaluate fine-tuned YOLOv8n (best.pt) on VisDrone2019-DET test-dev (shared 6-class & full 10-class)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from eval_utils import (
    SEED,
    SHARED_CLASSES,
    VISDRONE_TO_SHARED,
    evaluate_shared_categories,
    select_device,
)
from evaluate_baseline import draw_boxes_bgr

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def render_finetuned_and_comparisons(
    model_path: Path,
    dataset_dir: Path,
    selected_images: list[str],
    gt_dir: Path,
    baseline_dir: Path,
    finetuned_dir: Path,
    comparisons_dir: Path,
    device: str,
    imgsz: int = 640,
    conf_vis: float = 0.25,
) -> None:
    """Render fine-tuned detections and 3-panel side-by-side comparison figures."""
    finetuned_dir.mkdir(parents=True, exist_ok=True)
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))

    for idx, name in enumerate(selected_images, start=1):
        img_path = dataset_dir / "images" / "test" / name
        img_bgr = cv2.imread(str(img_path))

        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_vis, iou=0.65, max_det=300, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            raw_xyxy = res.boxes.xyxy.cpu().numpy()
            raw_conf = res.boxes.conf.cpu().numpy()
            raw_cls = res.boxes.cls.cpu().numpy().astype(np.int64)
            # Shared 6-class mapping for fair side-by-side comparison
            mask = np.array([int(c) in VISDRONE_TO_SHARED for c in raw_cls], dtype=bool)
            p_boxes = raw_xyxy[mask]
            p_conf = raw_conf[mask]
            p_cls = np.array([VISDRONE_TO_SHARED[int(c)] for c in raw_cls[mask]], dtype=np.int64)
        else:
            p_boxes = np.zeros((0, 4))
            p_conf = np.zeros((0,))
            p_cls = np.zeros((0,), dtype=np.int64)

        ft_vis = draw_boxes_bgr(img_bgr, p_boxes, p_cls, p_conf, SHARED_CLASSES)
        cv2.imwrite(str(finetuned_dir / name), ft_vis)

        # Build 3-panel side-by-side comparison (GT | Baseline | Fine-Tuned)
        gt_img = cv2.cvtColor(cv2.imread(str(gt_dir / name)), cv2.COLOR_BGR2RGB)
        base_img = cv2.cvtColor(cv2.imread(str(baseline_dir / name)), cv2.COLOR_BGR2RGB)
        ft_rgb = cv2.cvtColor(ft_vis, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=200)
        panels = [
            (gt_img, "Ground Truth (Shared Categories)"),
            (base_img, "Baseline YOLOv8n (COCO Pretrained)"),
            (ft_rgb, "Fine-Tuned YOLOv8n (VisDrone)"),
        ]
        for ax, (im, title) in zip(axes, panels):
            ax.imshow(im)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.axis("off")

        fig.suptitle(f"Qualitative Detection Comparison — Sample {idx}: {name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(comparisons_dir / f"comparison_{idx:02d}_{Path(name).stem}.png", dpi=220)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned YOLOv8n on VisDrone test-dev.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    cfg = yaml.safe_load((project_dir / "configs" / "training_config.yaml").read_text(encoding="utf-8"))
    data_yaml = (project_dir / cfg["data"]["data_yaml"]).resolve()
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_dir = Path(data_cfg["path"]).resolve()

    weights_path = (args.weights or (project_dir / "weights" / "best.pt")).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Fine-tuned weights not found at {weights_path}")

    device = select_device()
    eval_cfg = cfg["evaluation"]
    print(f"[INFO] Evaluating Fine-Tuned ({weights_path}) on device={device}")

    # 1. Fair 6-class shared-category evaluation (identical protocol to Baseline)
    eval_dir = project_dir / "results" / "finetuned_eval"
    shared_summary = evaluate_shared_categories(
        model_path=weights_path,
        dataset_dir=dataset_dir,
        pred_class_map=VISDRONE_TO_SHARED,
        gt_class_map=VISDRONE_TO_SHARED,
        device=device,
        save_dir=eval_dir,
        model_label="finetuned",
        imgsz=eval_cfg["imgsz"],
        batch_size=eval_cfg["batch_size"],
        conf_eval=eval_cfg["conf_eval"],
        iou_nms=eval_cfg["iou_nms"],
        max_det=eval_cfg["max_det"],
    )

    # 2. Full 10-class VisDrone evaluation via Ultralytics val(split='test')
    full10_dir = project_dir / "results" / "finetuned_eval_full10"
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=eval_cfg["imgsz"],
        batch=eval_cfg["batch_size"],
        conf=eval_cfg["conf_eval"],
        iou=eval_cfg["iou_nms"],
        max_det=eval_cfg["max_det"],
        device=device,
        plots=True,
        project=str(project_dir / "results"),
        name="finetuned_eval_full10",
        exist_ok=True,
        verbose=True,
    )

    mp10, mr10, map50_10, map50_95_10 = val_res.mean_results()
    full10_summary = {
        "model": "Fine-Tuned YOLOv8n (Full 10-Class VisDrone)",
        "num_test_images": shared_summary["num_test_images"],
        "imgsz": eval_cfg["imgsz"],
        "precision": round(float(mp10), 5),
        "recall": round(float(mr10), 5),
        "mAP50": round(float(map50_10), 5),
        "mAP50_95": round(float(map50_95_10), 5),
        "per_class": val_res.summary(),
    }
    (full10_dir / "finetuned_full10_metrics.json").write_text(json.dumps(full10_summary, indent=2), encoding="utf-8")
    pd.DataFrame(val_res.summary()).to_csv(full10_dir / "finetuned_per_class_10class.csv", index=False)

    # Save flat finetuned_metrics.csv (both Shared 6-Class and Full 10-Class rows)
    rows = [
        {
            "model": "Fine-Tuned YOLOv8n (VisDrone)",
            "eval_scope": "Shared 6 Categories (VisDrone test-dev)",
            "num_test_images": shared_summary["num_test_images"],
            "imgsz": shared_summary["imgsz"],
            "precision": shared_summary["precision"],
            "recall": shared_summary["recall"],
            "mAP@0.5": shared_summary["mAP50"],
            "mAP@0.5:0.95": shared_summary["mAP50_95"],
            "small_precision": shared_summary["small_object_metrics"]["precision"],
            "small_recall": shared_summary["small_object_metrics"]["recall"],
            "small_mAP@0.5": shared_summary["small_object_metrics"]["mAP50"],
            "small_mAP@0.5:0.95": shared_summary["small_object_metrics"]["mAP50_95"],
            "med_large_mAP@0.5": shared_summary["medium_large_object_metrics"]["mAP50"],
            "inference_ms_b1": shared_summary["speed"]["batch1_inference_ms"],
            "fps_b1": shared_summary["speed"]["batch1_fps"],
            f"inference_ms_b{eval_cfg['batch_size']}": shared_summary["speed"][f"batch{eval_cfg['batch_size']}_inference_ms"],
            f"fps_b{eval_cfg['batch_size']}": shared_summary["speed"][f"batch{eval_cfg['batch_size']}_fps"],
            "mean_conf_25": shared_summary["mean_conf_25"],
            "total_detections_conf25": shared_summary["total_detections_conf25"],
        },
        {
            "model": "Fine-Tuned YOLOv8n (VisDrone)",
            "eval_scope": "Full 10 VisDrone Categories (test-dev)",
            "num_test_images": full10_summary["num_test_images"],
            "imgsz": full10_summary["imgsz"],
            "precision": full10_summary["precision"],
            "recall": full10_summary["recall"],
            "mAP@0.5": full10_summary["mAP50"],
            "mAP@0.5:0.95": full10_summary["mAP50_95"],
            "small_precision": None,
            "small_recall": None,
            "small_mAP@0.5": None,
            "small_mAP@0.5:0.95": None,
            "med_large_mAP@0.5": None,
            "inference_ms_b1": shared_summary["speed"]["batch1_inference_ms"],
            "fps_b1": shared_summary["speed"]["batch1_fps"],
            f"inference_ms_b{eval_cfg['batch_size']}": shared_summary["speed"][f"batch{eval_cfg['batch_size']}_inference_ms"],
            f"fps_b{eval_cfg['batch_size']}": shared_summary["speed"][f"batch{eval_cfg['batch_size']}_fps"],
            "mean_conf_25": None,
            "total_detections_conf25": None,
        },
    ]
    pd.DataFrame(rows).to_csv(project_dir / "results" / "finetuned_metrics.csv", index=False)

    # Render fine-tuned samples and side-by-side comparisons
    sample_json = project_dir / "results" / "selected_sample_images.json"
    selected = json.loads(sample_json.read_text(encoding="utf-8"))
    render_finetuned_and_comparisons(
        model_path=weights_path,
        dataset_dir=dataset_dir,
        selected_images=selected,
        gt_dir=project_dir / "results" / "detection_samples" / "ground_truth",
        baseline_dir=project_dir / "results" / "detection_samples" / "baseline",
        finetuned_dir=project_dir / "results" / "detection_samples" / "finetuned",
        comparisons_dir=project_dir / "results" / "detection_samples" / "comparisons",
        device=device,
        imgsz=eval_cfg["imgsz"],
        conf_vis=eval_cfg["conf_vis"],
    )

    print("\n=== FINE-TUNED SHARED 6-CLASS SUMMARY ===")
    print(json.dumps(shared_summary, indent=2))
    print("\n=== FINE-TUNED FULL 10-CLASS SUMMARY ===")
    print(json.dumps(full10_summary, indent=2))


if __name__ == "__main__":
    main()
