"""Fine-tune YOLOv8n on VisDrone2019-DET and export weights, logs, and training curves."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from eval_utils import SEED, select_device


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_loss_curves(results_csv: Path, graphs_dir: Path) -> dict:
    """Plot high-resolution train/val box, cls, DFL loss curves and validation metrics from results.csv."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"]

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11})

    loss_specs = [
        ("train/box_loss", "val/box_loss", "Box Regression Loss", "loss_box.png"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss", "loss_cls.png"),
        ("train/dfl_loss", "val/dfl_loss", "Distribution Focal Loss (DFL)", "loss_dfl.png"),
    ]

    for train_col, val_col, title, fname in loss_specs:
        fig, ax = plt.subplots(figsize=(8.5, 5), dpi=240)
        ax.plot(epochs, df[train_col], label="Train Loss", color="#2563eb", linewidth=2.2, marker="o", markersize=3)
        ax.plot(epochs, df[val_col], label="Validation Loss", color="#dc2626", linewidth=2.2, marker="s", markersize=3)
        best_val_ep = int(df.loc[df[val_col].idxmin(), "epoch"])
        best_val = float(df[val_col].min())
        ax.axvline(best_val_ep, color="#6b7280", linestyle="--", alpha=0.7, label=f"Min Val Loss (Epoch {best_val_ep}: {best_val:.4f})")
        ax.set_title(f"YOLOv8n VisDrone Fine-Tuning: {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(graphs_dir / fname, dpi=250)
        plt.close(fig)

    # Combined validation mAP / P / R curve
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=240)
    ax.plot(epochs, df["metrics/precision(B)"], label="Precision", color="#10b981", linewidth=2.0)
    ax.plot(epochs, df["metrics/recall(B)"], label="Recall", color="#f59e0b", linewidth=2.0)
    ax.plot(epochs, df["metrics/mAP50(B)"], label="mAP@0.5", color="#2563eb", linewidth=2.3)
    ax.plot(epochs, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", color="#7c3aed", linewidth=2.3)

    fitness = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    best_idx = int(fitness.idxmax())
    best_epoch = int(df.loc[best_idx, "epoch"])
    ax.axvline(best_epoch, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Best Checkpoint (Epoch {best_epoch})")

    ax.set_title("Validation Detection Metrics Across Training Epochs (VisDrone Val Split)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(0.6, float(df["metrics/precision(B)"].max()) * 1.1))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, ncol=2)
    plt.tight_layout()
    plt.savefig(graphs_dir / "training_val_metrics.png", dpi=250)
    plt.close(fig)

    return {
        "total_epochs_completed": int(df["epoch"].max()),
        "best_epoch": best_epoch,
        "best_val_precision": round(float(df.loc[best_idx, "metrics/precision(B)"]), 5),
        "best_val_recall": round(float(df.loc[best_idx, "metrics/recall(B)"]), 5),
        "best_val_mAP50": round(float(df.loc[best_idx, "metrics/mAP50(B)"]), 5),
        "best_val_mAP50_95": round(float(df.loc[best_idx, "metrics/mAP50-95(B)"]), 5),
        "final_train_box_loss": round(float(df["train/box_loss"].iloc[-1]), 5),
        "final_val_box_loss": round(float(df["val/box_loss"].iloc[-1]), 5),
        "final_train_cls_loss": round(float(df["train/cls_loss"].iloc[-1]), 5),
        "final_val_cls_loss": round(float(df["val/cls_loss"].iloc[-1]), 5),
        "final_train_dfl_loss": round(float(df["train/dfl_loss"].iloc[-1]), 5),
        "final_val_dfl_loss": round(float(df["val/dfl_loss"].iloc[-1]), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on VisDrone2019-DET.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--batch", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt checkpoint if present.")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    cfg = yaml.safe_load((project_dir / "configs" / "training_config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    set_seeds(seed)

    tcfg = cfg["training"]
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch = args.batch if args.batch is not None else int(tcfg["batch"])
    device = select_device() if tcfg["device"] == "auto" else str(tcfg["device"])

    data_yaml = (project_dir / cfg["data"]["data_yaml"]).resolve()
    runs_dir = project_dir / "runs" / "detect"
    run_name = "yolov8n_visdrone"
    run_dir = runs_dir / run_name
    last_ckpt = run_dir / "weights" / "last.pt"

    env_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_selected": device,
        "cpu_count": os.cpu_count(),
        "epochs_configured": epochs,
        "batch_size": batch,
        "imgsz": int(tcfg["imgsz"]),
        "lr0": float(tcfg["lr0"]),
        "optimizer": tcfg["optimizer"],
        "patience": int(tcfg["patience"]),
        "seed": seed,
        "amp": bool(tcfg["amp"]),
    }
    print("=== TRAINING ENVIRONMENT & CONFIGURATION ===")
    print(json.dumps(env_info, indent=2))

    if args.resume and last_ckpt.exists():
        print(f"[INFO] Resuming training from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
    else:
        model = YOLO(cfg["model"]["pretrained_weights"])
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch,
            imgsz=int(tcfg["imgsz"]),
            lr0=float(tcfg["lr0"]),
            optimizer=str(tcfg["optimizer"]),
            patience=int(tcfg["patience"]),
            seed=seed,
            deterministic=bool(cfg["experiment"]["deterministic"]),
            device=device,
            workers=int(tcfg["workers"]),
            cos_lr=bool(tcfg["cos_lr"]),
            amp=bool(tcfg["amp"]),
            plots=bool(tcfg["plots"]),
            save=bool(tcfg["save"]),
            save_period=int(tcfg["save_period"]),
            val=bool(tcfg["val"]),
            project=str(runs_dir),
            name=run_name,
            exist_ok=True,
        )

    # Export best weights and training artifacts
    weights_dir = project_dir / "weights"
    logs_dir = project_dir / "results" / "training_logs"
    graphs_dir = project_dir / "results" / "graphs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    best_src = run_dir / "weights" / "best.pt"
    if not best_src.exists():
        raise FileNotFoundError(f"Expected best.pt not found at {best_src}")
    shutil.copy2(best_src, weights_dir / "best.pt")
    print(f"[SAVED] {weights_dir / 'best.pt'}")

    for artifact in ["results.csv", "args.yaml", "results.png", "labels.jpg", "labels_correlogram.jpg",
                     "confusion_matrix.png", "confusion_matrix_normalized.png",
                     "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png"]:
        src_f = run_dir / artifact
        if src_f.exists():
            shutil.copy2(src_f, logs_dir / artifact)

    summary = plot_loss_curves(logs_dir / "results.csv", graphs_dir)
    summary["environment"] = env_info
    (logs_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
