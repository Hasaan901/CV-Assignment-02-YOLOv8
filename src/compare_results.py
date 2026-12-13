"""Generate comparison tables, statistical summaries, and publication-quality visualizations."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from eval_utils import (
    COCO_TO_SHARED,
    SHARED_CLASSES,
    VISDRONE_TO_SHARED,
    load_yolo_gt_boxes,
    select_device,
)
from evaluate_baseline import draw_boxes_bgr


def copy_diagnostic_plots(project_dir: Path) -> None:
    """Copy key confusion matrices and PR curves into results/graphs/ with clear filenames."""
    graphs = project_dir / "results" / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)
    mappings = [
        (project_dir / "results" / "baseline_eval" / "confusion_matrix_normalized.png", graphs / "confusion_matrix_baseline_shared.png"),
        (project_dir / "results" / "baseline_eval" / "BoxPR_curve.png", graphs / "pr_curve_baseline_shared.png"),
        (project_dir / "results" / "finetuned_eval" / "confusion_matrix_normalized.png", graphs / "confusion_matrix_finetuned_shared.png"),
        (project_dir / "results" / "finetuned_eval" / "BoxPR_curve.png", graphs / "pr_curve_finetuned_shared.png"),
        (project_dir / "results" / "finetuned_eval_full10" / "confusion_matrix_normalized.png", graphs / "confusion_matrix_finetuned_10class.png"),
        (project_dir / "results" / "finetuned_eval_full10" / "BoxPR_curve.png", graphs / "pr_curve_finetuned_10class.png"),
    ]
    for src, dst in mappings:
        if src.exists():
            shutil.copy2(src, dst)


def make_bar_pair(
    labels: list[str],
    base_vals: list[float],
    ft_vals: list[float],
    title: str,
    ylabel: str,
    out_path: Path,
    ylim_max: float | None = None,
    fmt: str = "{:.3f}",
) -> None:
    """Create a clean grouped bar chart comparing Baseline vs Fine-Tuned."""
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11})
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=240)
    x = np.arange(len(labels))
    w = 0.35

    b1 = ax.bar(x - w / 2, base_vals, width=w, label="Baseline YOLOv8n (COCO)", color="#64748b", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, ft_vals, width=w, label="Fine-Tuned YOLOv8n (VisDrone)", color="#2563eb", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(fmt.format(val), xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    max_v = max(max(base_vals, default=0), max(ft_vals, default=0), 0.01)
    ax.set_ylim(0, ylim_max if ylim_max is not None else max_v * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_speed_and_fps(base: dict, ft: dict, batch_size: int, out_path: Path) -> None:
    """Plot inference time (ms) and FPS comparison side-by-side."""
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=240)

    configs = ["Batch = 1\n(Single Frame)", f"Batch = {batch_size}\n(Batched Eval)"]
    x = np.arange(2)
    w = 0.35

    ms_base = [base["speed"]["batch1_inference_ms"], base["speed"][f"batch{batch_size}_inference_ms"]]
    ms_ft = [ft["speed"]["batch1_inference_ms"], ft["speed"][f"batch{batch_size}_inference_ms"]]
    fps_base = [base["speed"]["batch1_fps"], base["speed"][f"batch{batch_size}_fps"]]
    fps_ft = [ft["speed"]["batch1_fps"], ft["speed"][f"batch{batch_size}_fps"]]

    for ax, v_b, v_f, title, ylabel in [
        (ax1, ms_base, ms_ft, "Inference Latency per Image (Lower is Faster)", "Time (ms / image)"),
        (ax2, fps_base, fps_ft, "Inference Throughput (Higher is Faster)", "Frames Per Second (FPS)"),
    ]:
        b1 = ax.bar(x - w / 2, v_b, width=w, label="Baseline YOLOv8n", color="#64748b", edgecolor="black", linewidth=0.6)
        b2 = ax.bar(x + w / 2, v_f, width=w, label="Fine-Tuned YOLOv8n", color="#10b981", edgecolor="black", linewidth=0.6)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.annotate(f"{val:.1f}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(max(v_b), max(v_f)) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True)

    fig.suptitle("Inference Speed & FPS Comparison (640x640, Same Hardware & Warm-up Protocol)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_confidence_distribution(base_confs: np.ndarray, ft_confs: np.ndarray, out_path: Path) -> None:
    """Compare detection confidence distributions (conf >= 0.25) across test-dev."""
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=240)

    bins = np.linspace(0.25, 1.0, 26)
    ax1.hist(base_confs, bins=bins, density=True, alpha=0.55, color="#64748b", edgecolor="black", linewidth=0.4,
             label=f"Baseline (n={len(base_confs):,}, mean={base_confs.mean():.3f})")
    ax1.hist(ft_confs, bins=bins, density=True, alpha=0.55, color="#2563eb", edgecolor="black", linewidth=0.4,
             label=f"Fine-Tuned (n={len(ft_confs):,}, mean={ft_confs.mean():.3f})")
    ax1.set_title("Normalized Confidence Score Density (conf >= 0.25)")
    ax1.set_xlabel("Detection Confidence Score")
    ax1.set_ylabel("Density")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True)

    bp = ax2.boxplot([base_confs, ft_confs], tick_labels=["Baseline YOLOv8n", "Fine-Tuned YOLOv8n"], patch_artist=True,
                     boxprops=dict(linewidth=1.2), medianprops=dict(color="#ef4444", linewidth=2))
    bp["boxes"][0].set_facecolor("#cbd5e1")
    bp["boxes"][1].set_facecolor("#93c5fd")
    ax2.set_title("Confidence Score Summary Statistics")
    ax2.set_ylabel("Confidence Score")
    ax2.set_ylim(0.2, 1.02)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Detection Confidence Score Comparison on VisDrone Test-Dev", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_diagnostic_cases(
    project_dir: Path,
    dataset_dir: Path,
    device: str,
    imgsz: int = 640,
    conf_vis: float = 0.25,
) -> dict[str, str]:
    """Select and render genuine examples of crowded scenes, missed detections, and false positives."""
    base_df = pd.read_csv(project_dir / "results" / "baseline_eval" / "baseline_per_image_summary.csv")
    ft_df = pd.read_csv(project_dir / "results" / "finetuned_eval" / "finetuned_per_image_summary.csv")
    merged = base_df.merge(ft_df, on=["image", "gt_count", "gt_small_count"], suffixes=("_base", "_ft"))

    merged["tp_gain"] = merged["tp_iou50_conf25_ft"] - merged["tp_iou50_conf25_base"]
    # 1. Crowded scene with highest GT count
    crowded_img = str(merged.sort_values("gt_count", ascending=False).iloc[0]["image"])
    # 2. Missed detections by baseline recovered by fine-tuned (highest recall gain on small-heavy image)
    missed_pool = merged[(merged["image"] != crowded_img) & (merged["gt_small_count"] >= 10)]
    missed_img = str(missed_pool.sort_values("tp_gain", ascending=False).iloc[0]["image"])
    # 3. False positive diagnostic (highest FP count in fine-tuned excluding previous two)
    fp_pool = merged[~merged["image"].isin([crowded_img, missed_img])]
    fp_img = str(fp_pool.sort_values("fp_iou50_conf25_ft", ascending=False).iloc[0]["image"])

    base_model = YOLO("yolov8n.pt")
    ft_model = YOLO(str(project_dir / "weights" / "best.pt"))

    cases = [
        ("Crowded Scene (Dense Small Objects)", crowded_img),
        ("Missed Detections Recovered by Fine-Tuning", missed_img),
        ("False Positives & Residual Errors in Fine-Tuned Model", fp_img),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18, 15), dpi=200)
    for row_idx, (case_title, img_name) in enumerate(cases):
        img_path = dataset_dir / "images" / "test" / img_name
        lbl_path = dataset_dir / "labels" / "test" / f"{img_path.stem}.txt"
        img_bgr = cv2.imread(str(img_path))
        ih, iw = img_bgr.shape[:2]

        gt_boxes, gt_cls, _ = load_yolo_gt_boxes(lbl_path, iw, ih, VISDRONE_TO_SHARED)
        gt_vis = cv2.cvtColor(draw_boxes_bgr(img_bgr, gt_boxes, gt_cls, None, SHARED_CLASSES), cv2.COLOR_BGR2RGB)

        def _predict_mapped(model: YOLO, cmap: dict[int, int]):
            res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_vis, iou=0.65, max_det=300, device=device, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=np.int64)
            xyxy = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(np.int64)
            mask = np.array([int(c) in cmap for c in cls], dtype=bool)
            return xyxy[mask], conf[mask], np.array([cmap[int(c)] for c in cls[mask]], dtype=np.int64)

        b_boxes, b_conf, b_cls = _predict_mapped(base_model, COCO_TO_SHARED)
        f_boxes, f_conf, f_cls = _predict_mapped(ft_model, VISDRONE_TO_SHARED)

        base_vis = cv2.cvtColor(draw_boxes_bgr(img_bgr, b_boxes, b_cls, b_conf, SHARED_CLASSES), cv2.COLOR_BGR2RGB)
        ft_vis = cv2.cvtColor(draw_boxes_bgr(img_bgr, f_boxes, f_cls, f_conf, SHARED_CLASSES), cv2.COLOR_BGR2RGB)

        row_stats = merged[merged["image"] == img_name].iloc[0]
        titles = [
            f"{case_title}\nGT ({img_name}): {int(row_stats['gt_count'])} objs ({int(row_stats['gt_small_count'])} small)",
            f"Baseline: TP={int(row_stats['tp_iou50_conf25_base'])}, FP={int(row_stats['fp_iou50_conf25_base'])}, FN={int(row_stats['fn_iou50_conf25_base'])}",
            f"Fine-Tuned: TP={int(row_stats['tp_iou50_conf25_ft'])}, FP={int(row_stats['fp_iou50_conf25_ft'])}, FN={int(row_stats['fn_iou50_conf25_ft'])}",
        ]
        for col_idx, (im, t) in enumerate(zip([gt_vis, base_vis, ft_vis], titles)):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            ax.set_title(t, fontsize=10, fontweight="bold")
            ax.axis("off")

    fig.suptitle("Diagnostic Error Analysis: Crowded Scenes, Missed Detections, and False Positives (conf >= 0.25)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = project_dir / "results" / "graphs" / "crowded_missed_fp_examples.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)

    return {"crowded_scene": crowded_img, "missed_recovered": missed_img, "false_positives": fp_img}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Baseline and Fine-Tuned YOLOv8n results.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    cfg = yaml.safe_load((project_dir / "configs" / "training_config.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((project_dir / "configs" / "data.yaml").read_text(encoding="utf-8"))
    dataset_dir = Path(data_cfg["path"]).resolve()
    batch_size = int(cfg["evaluation"]["batch_size"])

    base = json.loads((project_dir / "results" / "baseline_eval" / "baseline_shared_metrics.json").read_text(encoding="utf-8"))
    ft = json.loads((project_dir / "results" / "finetuned_eval" / "finetuned_shared_metrics.json").read_text(encoding="utf-8"))

    # Build required comparison table
    rows = [
        ("Precision", base["precision"], ft["precision"]),
        ("Recall", base["recall"], ft["recall"]),
        ("mAP@0.5", base["mAP50"], ft["mAP50"]),
        ("mAP@0.5:0.95", base["mAP50_95"], ft["mAP50_95"]),
        ("Inference time (ms, batch=1)", base["speed"]["batch1_inference_ms"], ft["speed"]["batch1_inference_ms"]),
        ("FPS (batch=1)", base["speed"]["batch1_fps"], ft["speed"]["batch1_fps"]),
        (f"Inference time (ms, batch={batch_size})", base["speed"][f"batch{batch_size}_inference_ms"], ft["speed"][f"batch{batch_size}_inference_ms"]),
        (f"FPS (batch={batch_size})", base["speed"][f"batch{batch_size}_fps"], ft["speed"][f"batch{batch_size}_fps"]),
        ("Small-Object Precision (<32x32 px)", base["small_object_metrics"]["precision"], ft["small_object_metrics"]["precision"]),
        ("Small-Object Recall (<32x32 px)", base["small_object_metrics"]["recall"], ft["small_object_metrics"]["recall"]),
        ("Small-Object mAP@0.5 (<32x32 px)", base["small_object_metrics"]["mAP50"], ft["small_object_metrics"]["mAP50"]),
        ("Small-Object mAP@0.5:0.95 (<32x32 px)", base["small_object_metrics"]["mAP50_95"], ft["small_object_metrics"]["mAP50_95"]),
        ("Medium/Large mAP@0.5 (>=32x32 px)", base["medium_large_object_metrics"]["mAP50"], ft["medium_large_object_metrics"]["mAP50"]),
        ("Mean Confidence (conf >= 0.25)", base["mean_conf_25"], ft["mean_conf_25"]),
        ("Total Detections (conf >= 0.25)", base["total_detections_conf25"], ft["total_detections_conf25"]),
    ]

    comp_records = []
    for metric_name, b_val, f_val in rows:
        diff = round(float(f_val) - float(b_val), 5)
        pct = round((diff / float(b_val) * 100.0), 2) if float(b_val) != 0 else None
        comp_records.append({
            "Metric": metric_name,
            "Baseline YOLOv8n": b_val,
            "Fine-Tuned YOLOv8n": f_val,
            "Difference": diff,
            "Relative Change (%)": pct,
        })
    comp_df = pd.DataFrame(comp_records)
    comp_df.to_csv(project_dir / "results" / "comparison.csv", index=False)

    graphs_dir = project_dir / "results" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    copy_diagnostic_plots(project_dir)

    # Per-class merged table
    b_cls = pd.read_csv(project_dir / "results" / "baseline_eval" / "baseline_per_class_shared.csv")
    f_cls = pd.read_csv(project_dir / "results" / "finetuned_eval" / "finetuned_per_class_shared.csv")
    cls_merged = b_cls.merge(f_cls, on=["Class", "Images", "Instances"], suffixes=("_Baseline", "_FineTuned"))
    cls_merged.to_csv(project_dir / "results" / "per_class_shared_comparison.csv", index=False)

    classes = cls_merged["Class"].tolist()
    # 1. Precision comparison (overall + per-class)
    make_bar_pair(
        ["Overall (Mean)"] + classes,
        [base["precision"]] + cls_merged["Box-P_Baseline"].tolist(),
        [ft["precision"]] + cls_merged["Box-P_FineTuned"].tolist(),
        "Precision Comparison: Baseline vs Fine-Tuned YOLOv8n (VisDrone Test-Dev Shared Classes)",
        "Precision",
        graphs_dir / "precision_comparison.png",
        ylim_max=1.0,
    )
    # 2. Recall comparison (overall + per-class)
    make_bar_pair(
        ["Overall (Mean)"] + classes,
        [base["recall"]] + cls_merged["Box-R_Baseline"].tolist(),
        [ft["recall"]] + cls_merged["Box-R_FineTuned"].tolist(),
        "Recall Comparison: Baseline vs Fine-Tuned YOLOv8n (VisDrone Test-Dev Shared Classes)",
        "Recall",
        graphs_dir / "recall_comparison.png",
        ylim_max=0.9,
    )
    # 3. mAP comparison (overall + small + med/large)
    make_bar_pair(
        ["Overall mAP@0.5", "Overall mAP@0.5:0.95", "Small mAP@0.5", "Small mAP@0.5:0.95", "Med/Large mAP@0.5"],
        [base["mAP50"], base["mAP50_95"], base["small_object_metrics"]["mAP50"], base["small_object_metrics"]["mAP50_95"], base["medium_large_object_metrics"]["mAP50"]],
        [ft["mAP50"], ft["mAP50_95"], ft["small_object_metrics"]["mAP50"], ft["small_object_metrics"]["mAP50_95"], ft["medium_large_object_metrics"]["mAP50"]],
        "mAP Comparison Across Overall and Size-Stratified Subsets",
        "mAP Score",
        graphs_dir / "map_comparison.png",
        ylim_max=0.85,
    )
    # 4. Per-class mAP@0.5
    make_bar_pair(
        classes,
        cls_merged["mAP50_Baseline"].tolist(),
        cls_merged["mAP50_FineTuned"].tolist(),
        "Per-Class mAP@0.5 Comparison (Shared VisDrone Categories)",
        "mAP@0.5",
        graphs_dir / "per_class_map50_comparison.png",
        ylim_max=0.9,
    )
    # 5. Speed & FPS
    plot_speed_and_fps(base, ft, batch_size, graphs_dir / "inference_speed_fps_comparison.png")
    # 6. Confidence scores
    b_confs = np.load(project_dir / "results" / "baseline_eval" / "baseline_conf_scores_25.npy")
    f_confs = np.load(project_dir / "results" / "finetuned_eval" / "finetuned_conf_scores_25.npy")
    plot_confidence_distribution(b_confs, f_confs, graphs_dir / "confidence_score_comparison.png")

    # 7. Diagnostic crowded/missed/false positive examples
    device = select_device()
    diag_names = plot_diagnostic_cases(
        project_dir,
        dataset_dir,
        device=device,
        imgsz=int(cfg["evaluation"]["imgsz"]),
        conf_vis=float(cfg["evaluation"]["conf_vis"]),
    )
    (project_dir / "results" / "diagnostic_cases.json").write_text(json.dumps(diag_names, indent=2), encoding="utf-8")

    print("\n=== FINAL MODEL COMPARISON TABLE ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
