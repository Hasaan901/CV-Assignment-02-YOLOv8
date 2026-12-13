"""Shared evaluation, class-mapping, small-object metric, and inference benchmarking utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics, _match_iou, box_iou

SEED = 42

VISDRONE_CLASSES: dict[int, str] = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

SHARED_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}

# COCO 80-class IDs -> Shared 6-class IDs
COCO_TO_SHARED: dict[int, int] = {
    0: 0,  # person -> person
    1: 1,  # bicycle -> bicycle
    2: 2,  # car -> car
    3: 3,  # motorcycle -> motorcycle
    5: 4,  # bus -> bus
    7: 5,  # truck -> truck
}

# VisDrone 10-class IDs -> Shared 6-class IDs
# Note: pedestrian (0) and people (1) merge into 'person';
# van (4), tricycle (6), awning-tricycle (7) have no exact COCO counterpart and are excluded in shared eval.
VISDRONE_TO_SHARED: dict[int, int] = {
    0: 0,  # pedestrian -> person
    1: 0,  # people -> person
    2: 1,  # bicycle -> bicycle
    3: 2,  # car -> car
    9: 3,  # motor -> motorcycle
    8: 4,  # bus -> bus
    5: 5,  # truck -> truck
}

SMALL_OBJ_AREA_640 = 32 * 32  # 1024 px^2 at 640x640 letterboxed resolution


def select_device() -> str:
    """Select best available compute device: CUDA -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    """Synchronize accelerator before/after timing."""
    if device.startswith("cuda") or device == "0":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int, class_map: dict[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load YOLO-format labels into pixel xyxy boxes, mapped class IDs, and 640-scale areas."""
    boxes, classes, areas_640 = [], [], []
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    scale = min(640.0 / img_w, 640.0 / img_h)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cls_raw, xc, yc, wn, hn = map(float, line.split())
        cls_int = int(cls_raw)
        if class_map is not None:
            if cls_int not in class_map:
                continue
            cls_mapped = class_map[cls_int]
        else:
            cls_mapped = cls_int

        x1 = (xc - wn / 2.0) * img_w
        y1 = (yc - hn / 2.0) * img_h
        x2 = (xc + wn / 2.0) * img_w
        y2 = (yc + hn / 2.0) * img_h
        bw_640 = (x2 - x1) * scale
        bh_640 = (y2 - y1) * scale
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_mapped)
        areas_640.append(bw_640 * bh_640)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64), np.asarray(areas_640, dtype=np.float32)


def benchmark_inference_speed(
    model: YOLO,
    image_paths: list[Path],
    device: str,
    imgsz: int = 640,
    batch_size: int = 16,
    warmup_images: int = 20,
    timed_images: int = 200,
) -> dict[str, float]:
    """Measure warm-up-excluded inference latency (ms/image) and FPS for batch=1 and batch=batch_size."""
    sample_imgs = [str(p) for p in image_paths[: max(warmup_images, timed_images)]]
    warmup_subset = sample_imgs[:warmup_images]
    eval_subset = sample_imgs[:timed_images]

    # Warm-up passes
    for img in warmup_subset:
        _ = model.predict(source=img, imgsz=imgsz, device=device, conf=0.25, iou=0.65, verbose=False)
    sync_device(device)

    # Batch = 1 timing (single-frame latency relevant to real-time streams)
    t0 = time.perf_counter()
    for img in eval_subset:
        _ = model.predict(source=img, imgsz=imgsz, device=device, conf=0.25, iou=0.65, verbose=False)
    sync_device(device)
    elapsed_b1 = time.perf_counter() - t0
    ms_per_img_b1 = (elapsed_b1 / len(eval_subset)) * 1000.0
    fps_b1 = len(eval_subset) / elapsed_b1

    # Batch = batch_size timing (matching evaluation batch configuration)
    sync_device(device)
    t1 = time.perf_counter()
    for i in range(0, len(eval_subset), batch_size):
        batch = eval_subset[i : i + batch_size]
        _ = model.predict(source=batch, imgsz=imgsz, batch=len(batch), device=device, conf=0.25, iou=0.65, verbose=False)
    sync_device(device)
    elapsed_bn = time.perf_counter() - t1
    ms_per_img_bn = (elapsed_bn / len(eval_subset)) * 1000.0
    fps_bn = len(eval_subset) / elapsed_bn

    return {
        "timed_images": len(eval_subset),
        "warmup_images": len(warmup_subset),
        "batch1_inference_ms": round(ms_per_img_b1, 3),
        "batch1_fps": round(fps_b1, 2),
        f"batch{batch_size}_inference_ms": round(ms_per_img_bn, 3),
        f"batch{batch_size}_fps": round(fps_bn, 2),
    }


def _compute_size_filtered_metrics(
    per_image_records: list[dict[str, Any]],
    names: dict[int, str],
    area_min: float,
    area_max: float,
) -> dict[str, float]:
    """Compute COCO-style size-stratified Precision, Recall, mAP@0.5, mAP@0.5:0.95.

    Ground-truth boxes outside [area_min, area_max) are marked ignored: predictions matching
    ignored GT boxes are excluded rather than penalized as false positives; unmatched predictions
    whose own 640-scale area lies outside [area_min, area_max) are also excluded.
    """
    iouv = np.linspace(0.5, 0.95, 10)
    metrics = DetMetrics(names=names)

    for rec in per_image_records:
        gt_boxes = rec["gt_boxes"]
        gt_cls = rec["gt_cls"]
        gt_areas = rec["gt_areas"]
        pred_boxes = rec["pred_boxes"]
        pred_conf = rec["pred_conf"]
        pred_cls = rec["pred_cls"]
        pred_areas = rec["pred_areas"]
        img_name = rec["img_name"]

        in_range_gt = (gt_areas >= area_min) & (gt_areas < area_max)
        keep_gt_boxes = gt_boxes[in_range_gt]
        keep_gt_cls = gt_cls[in_range_gt]

        if len(pred_boxes) == 0:
            if len(keep_gt_cls):
                metrics.update_stats({
                    "tp": np.zeros((0, len(iouv)), dtype=bool),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "pred_cls": np.zeros((0,), dtype=np.int64),
                    "target_cls": keep_gt_cls,
                    "target_img": np.unique(keep_gt_cls),
                    "im_name": img_name,
                })
            continue

        # Sort predictions descending by confidence
        order = np.argsort(-pred_conf)
        p_boxes = pred_boxes[order]
        p_conf = pred_conf[order]
        p_cls = pred_cls[order]
        p_areas = pred_areas[order]

        # Match against ALL GT first (greedy IoU matching per class) to identify predictions explained by out-of-range GT
        tp_full = np.zeros((len(p_boxes), len(iouv)), dtype=bool)
        matched_to_ignored_gt = np.zeros(len(p_boxes), dtype=bool)

        if len(gt_boxes) > 0:
            iou_all = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(p_boxes)).numpy()
            same_cls = gt_cls[:, None] == p_cls[None, :]
            iou_cls = iou_all * same_cls

            # Greedy matching at IoU >= 0.5 to determine whether prediction belongs to ignored GT
            used_gt = set()
            for p_idx in range(len(p_boxes)):
                best_gt = -1
                best_iou = 0.5
                for g_idx in range(len(gt_boxes)):
                    if g_idx in used_gt:
                        continue
                    if iou_cls[g_idx, p_idx] >= best_iou:
                        best_iou = iou_cls[g_idx, p_idx]
                        best_gt = g_idx
                if best_gt >= 0:
                    used_gt.add(best_gt)
                    if not in_range_gt[best_gt]:
                        matched_to_ignored_gt[p_idx] = True

        # Filter out predictions matched to ignored GT, or unmatched predictions outside target size range
        in_range_pred = (p_areas >= area_min) & (p_areas < area_max)
        keep_pred_mask = (~matched_to_ignored_gt) & (in_range_pred | (~matched_to_ignored_gt & False))
        # Also keep any prediction that matched an in-range GT even if its predicted box slightly crossed size boundary
        if len(keep_gt_boxes) > 0:
            iou_keep = box_iou(torch.from_numpy(keep_gt_boxes), torch.from_numpy(p_boxes)).numpy()
            iou_keep_cls = iou_keep * (keep_gt_cls[:, None] == p_cls[None, :])
            matches_in_range_gt = (iou_keep_cls.max(axis=0) >= 0.5) & (~matched_to_ignored_gt)
            keep_pred_mask = keep_pred_mask | matches_in_range_gt

        p_boxes_f = p_boxes[keep_pred_mask]
        p_conf_f = p_conf[keep_pred_mask]
        p_cls_f = p_cls[keep_pred_mask]

        if len(keep_gt_boxes) > 0 and len(p_boxes_f) > 0:
            iou_mat = box_iou(torch.from_numpy(keep_gt_boxes), torch.from_numpy(p_boxes_f)).numpy()
            iou_mat = iou_mat * (keep_gt_cls[:, None] == p_cls_f[None, :])
            tp_f = _match_iou(iou_mat, iouv)
        else:
            tp_f = np.zeros((len(p_boxes_f), len(iouv)), dtype=bool)

        metrics.update_stats({
            "tp": tp_f,
            "conf": p_conf_f,
            "pred_cls": p_cls_f,
            "target_cls": keep_gt_cls,
            "target_img": np.unique(keep_gt_cls),
            "im_name": img_name,
        })

    metrics.process(plot=False)
    mp, mr, map50, map50_95 = metrics.mean_results()
    return {
        "precision": round(float(mp), 5),
        "recall": round(float(mr), 5),
        "mAP50": round(float(map50), 5),
        "mAP50_95": round(float(map50_95), 5),
    }


def evaluate_shared_categories(
    model_path: str | Path,
    dataset_dir: Path,
    pred_class_map: dict[int, int],
    gt_class_map: dict[int, int],
    device: str,
    save_dir: Path,
    model_label: str,
    imgsz: int = 640,
    batch_size: int = 16,
    conf_eval: float = 0.001,
    iou_nms: float = 0.65,
    max_det: int = 300,
) -> dict[str, Any]:
    """Evaluate any YOLO model (COCO baseline or VisDrone fine-tuned) on VisDrone test-dev using shared categories."""
    save_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir = dataset_dir / "images" / "test"
    test_lbl_dir = dataset_dir / "labels" / "test"
    image_paths = sorted(test_img_dir.glob("*.jpg"))
    assert len(image_paths) > 0, f"No test images found in {test_img_dir}"

    model = YOLO(str(model_path))
    iouv = np.linspace(0.5, 0.95, 10)
    det_metrics = DetMetrics(names=SHARED_CLASSES)
    conf_mat = ConfusionMatrix(names=SHARED_CLASSES)

    per_image_records: list[dict[str, Any]] = []
    conf_scores_vis: list[float] = []
    per_image_summary: list[dict[str, Any]] = []

    # Run batched prediction across the exact test image list
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=imgsz,
            batch=len(batch_paths),
            conf=conf_eval,
            iou=iou_nms,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for img_path, res in zip(batch_paths, results):
            ih, iw = res.orig_shape
            scale = min(640.0 / iw, 640.0 / ih)
            lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
            gt_boxes, gt_cls, gt_areas = load_yolo_gt_boxes(lbl_path, iw, ih, gt_class_map)

            if res.boxes is not None and len(res.boxes) > 0:
                raw_xyxy = res.boxes.xyxy.cpu().numpy()
                raw_conf = res.boxes.conf.cpu().numpy()
                raw_cls = res.boxes.cls.cpu().numpy().astype(np.int64)
                valid_mask = np.array([int(c) in pred_class_map for c in raw_cls], dtype=bool)
                pred_boxes = raw_xyxy[valid_mask].astype(np.float32)
                pred_conf = raw_conf[valid_mask].astype(np.float32)
                pred_cls = np.array([pred_class_map[int(c)] for c in raw_cls[valid_mask]], dtype=np.int64)
            else:
                pred_boxes = np.zeros((0, 4), dtype=np.float32)
                pred_conf = np.zeros((0,), dtype=np.float32)
                pred_cls = np.zeros((0,), dtype=np.int64)

            if len(pred_boxes) > 0:
                order = np.argsort(-pred_conf)
                pred_boxes = pred_boxes[order]
                pred_conf = pred_conf[order]
                pred_cls = pred_cls[order]
                pw = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * scale
                ph = np.maximum(0.0, pred_boxes[:, 3] - pred_boxes[:, 1]) * scale
                pred_areas = (pw * ph).astype(np.float32)
            else:
                pred_areas = np.zeros((0,), dtype=np.float32)

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_boxes)).numpy()
                iou_cls = iou_mat * (gt_cls[:, None] == pred_cls[None, :])
                tp = _match_iou(iou_cls, iouv)
            else:
                tp = np.zeros((len(pred_boxes), len(iouv)), dtype=bool)

            det_metrics.update_stats({
                "tp": tp,
                "conf": pred_conf,
                "pred_cls": pred_cls,
                "target_cls": gt_cls,
                "target_img": np.unique(gt_cls),
                "im_name": img_path.name,
            })

            conf_mat.process_batch(
                {
                    "bboxes": torch.from_numpy(pred_boxes),
                    "conf": torch.from_numpy(pred_conf),
                    "cls": torch.from_numpy(pred_cls.astype(np.float32)),
                },
                {
                    "bboxes": torch.from_numpy(gt_boxes),
                    "cls": torch.from_numpy(gt_cls.astype(np.float32)),
                },
            )

            # Track visualization confidence scores (conf >= 0.25)
            vis_mask = pred_conf >= 0.25
            conf_scores_vis.extend(pred_conf[vis_mask].tolist())

            tp_05_vis = int(tp[vis_mask, 0].sum()) if vis_mask.any() else 0
            fp_05_vis = int(vis_mask.sum()) - tp_05_vis
            per_image_summary.append({
                "image": img_path.name,
                "gt_count": int(len(gt_boxes)),
                "gt_small_count": int(np.sum(gt_areas < SMALL_OBJ_AREA_640)),
                "pred_count_conf25": int(vis_mask.sum()),
                "tp_iou50_conf25": tp_05_vis,
                "fp_iou50_conf25": fp_05_vis,
                "fn_iou50_conf25": int(len(gt_boxes)) - tp_05_vis,
                "mean_conf_25": round(float(pred_conf[vis_mask].mean()), 4) if vis_mask.any() else 0.0,
            })

            per_image_records.append({
                "img_name": img_path.name,
                "gt_boxes": gt_boxes,
                "gt_cls": gt_cls,
                "gt_areas": gt_areas,
                "pred_boxes": pred_boxes,
                "pred_conf": pred_conf,
                "pred_cls": pred_cls,
                "pred_areas": pred_areas,
            })

    det_metrics.process(save_dir=save_dir, plot=True)
    conf_mat.plot(save_dir=save_dir, normalize=True)
    conf_mat.plot(save_dir=save_dir, normalize=False)

    mp, mr, map50, map50_95 = det_metrics.mean_results()
    per_class = det_metrics.summary()

    # Small vs Medium/Large object metrics
    small_metrics = _compute_size_filtered_metrics(per_image_records, SHARED_CLASSES, 0.0, float(SMALL_OBJ_AREA_640))
    med_large_metrics = _compute_size_filtered_metrics(per_image_records, SHARED_CLASSES, float(SMALL_OBJ_AREA_640), 1e12)

    # Inference speed benchmark with warm-up
    speed = benchmark_inference_speed(model, image_paths, device=device, imgsz=imgsz, batch_size=batch_size)

    summary = {
        "model": model_label,
        "model_path": str(model_path),
        "device": device,
        "num_test_images": len(image_paths),
        "imgsz": imgsz,
        "batch_size": batch_size,
        "precision": round(float(mp), 5),
        "recall": round(float(mr), 5),
        "mAP50": round(float(map50), 5),
        "mAP50_95": round(float(map50_95), 5),
        "small_object_metrics": small_metrics,
        "medium_large_object_metrics": med_large_metrics,
        "speed": speed,
        "per_class_shared": per_class,
        "total_detections_conf25": len(conf_scores_vis),
        "mean_conf_25": round(float(np.mean(conf_scores_vis)) if conf_scores_vis else 0.0, 5),
        "median_conf_25": round(float(np.median(conf_scores_vis)) if conf_scores_vis else 0.0, 5),
    }

    (save_dir / f"{model_label}_shared_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_class).to_csv(save_dir / f"{model_label}_per_class_shared.csv", index=False)
    pd.DataFrame(per_image_summary).to_csv(save_dir / f"{model_label}_per_image_summary.csv", index=False)
    np.save(save_dir / f"{model_label}_conf_scores_25.npy", np.asarray(conf_scores_vis, dtype=np.float32))

    return summary
