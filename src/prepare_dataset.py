"""Dataset download, inspection, YOLO conversion, leakage check, and statistics for VisDrone2019-DET."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

VISDRONE_URLS = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "test": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}

VISDRONE_RAW_FOLDERS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}

VISDRONE_CLASSES = {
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


def download_file(url: str, dest: Path) -> None:
    """Download a file with progress reporting if not already present."""
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] Already downloaded: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url} -> {dest}")
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=dest.name) as pbar:
        def _hook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0 and pbar.total != total_size:
                pbar.total = total_size
            pbar.update(block_size)

        urllib.request.urlretrieve(url, dest, reporthook=_hook)


def extract_zip(zip_path: Path, extract_dir: Path, expected_folder: str) -> Path:
    """Extract a dataset zip archive if its target folder is not yet extracted."""
    target = extract_dir / expected_folder
    if target.exists() and (target / "images").exists() and (target / "annotations").exists():
        print(f"[SKIP] Already extracted: {target}")
        return target
    print(f"[EXTRACT] {zip_path.name} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return target


def md5_file(path: Path) -> str:
    """Compute MD5 digest of a file to verify zero duplicate-image leakage across splits."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_split(raw_dir: Path, out_dir: Path, split: str) -> dict:
    """Convert VisDrone annotations to YOLO format, filtering ignored regions/categories and invalid boxes."""
    src_img_dir = raw_dir / "images"
    src_ann_dir = raw_dir / "annotations"
    dst_img_dir = out_dir / "images" / split
    dst_lbl_dir = out_dir / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(src_img_dir.glob("*.jpg"))
    stats = {
        "split": split,
        "num_images": len(img_files),
        "images_with_annotations": 0,
        "images_empty_after_filter": 0,
        "raw_annotations": 0,
        "valid_annotations": 0,
        "skipped_ignored_region_score0": 0,
        "skipped_ignored_category": 0,
        "skipped_invalid_bbox": 0,
        "skipped_malformed": 0,
        "class_counts": Counter(),
        "areas_orig_px": [],
        "areas_640_px": [],
        "widths_orig": [],
        "heights_orig": [],
        "image_hashes": {},
    }

    for img_path in tqdm(img_files, desc=f"Converting {split}"):
        dst_img = dst_img_dir / img_path.name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        stats["image_hashes"][img_path.name] = md5_file(dst_img)

        with Image.open(img_path) as im:
            img_w, img_h = im.size
        stats["widths_orig"].append(img_w)
        stats["heights_orig"].append(img_h)

        ann_path = src_ann_dir / f"{img_path.stem}.txt"
        yolo_lines = []

        if ann_path.exists():
            raw_lines = ann_path.read_text(encoding="utf-8").strip().splitlines()
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                stats["raw_annotations"] += 1
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    stats["skipped_malformed"] += 1
                    continue
                try:
                    x, y, w, h = map(float, parts[:4])
                    score = int(float(parts[4]))
                    cat = int(float(parts[5]))
                except ValueError:
                    stats["skipped_malformed"] += 1
                    continue

                # VisDrone specification: score == 0 marks ignored regions
                if score == 0:
                    stats["skipped_ignored_region_score0"] += 1
                    continue

                # Valid target categories in VisDrone-DET are 1..10 (0=ignored region, 11=others)
                if cat < 1 or cat > 10:
                    stats["skipped_ignored_category"] += 1
                    continue

                # Validate and clip bounding box to image boundaries
                if w <= 0 or h <= 0:
                    stats["skipped_invalid_bbox"] += 1
                    continue

                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(img_w), x + w)
                y2 = min(float(img_h), y + h)
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    stats["skipped_invalid_bbox"] += 1
                    continue

                x_center = ((x1 + x2) / 2.0) / img_w
                y_center = ((y1 + y2) / 2.0) / img_h
                w_norm = bw / img_w
                h_norm = bh / img_h

                if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0 and 0.0 < w_norm <= 1.0 and 0.0 < h_norm <= 1.0):
                    stats["skipped_invalid_bbox"] += 1
                    continue

                cls_id = cat - 1
                yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                stats["valid_annotations"] += 1
                stats["class_counts"][VISDRONE_CLASSES[cls_id]] += 1
                stats["areas_orig_px"].append(bw * bh)
                # Area at 640x640 letterboxed resolution
                scale = min(640.0 / img_w, 640.0 / img_h)
                stats["areas_640_px"].append((bw * scale) * (bh * scale))

        if yolo_lines:
            stats["images_with_annotations"] += 1
        else:
            stats["images_empty_after_filter"] += 1

        (dst_lbl_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines), encoding="utf-8")

    return stats


def check_leakage(all_stats: dict[str, dict]) -> dict:
    """Verify zero filename or MD5 image overlap across train/val/test."""
    splits = list(all_stats.keys())
    overlap_report = {"filename_overlaps": {}, "md5_overlaps": {}, "leakage_detected": False}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            names1 = set(all_stats[s1]["image_hashes"].keys())
            names2 = set(all_stats[s2]["image_hashes"].keys())
            hashes1 = set(all_stats[s1]["image_hashes"].values())
            hashes2 = set(all_stats[s2]["image_hashes"].values())
            name_ov = sorted(names1 & names2)
            hash_ov = sorted(hashes1 & hashes2)
            overlap_report["filename_overlaps"][f"{s1}_vs_{s2}"] = len(name_ov)
            overlap_report["md5_overlaps"][f"{s1}_vs_{s2}"] = len(hash_ov)
            if name_ov or hash_ov:
                overlap_report["leakage_detected"] = True
    return overlap_report


def generate_dataset_visuals(dataset_dir: Path, all_stats: dict[str, dict], graphs_dir: Path, gt_dir: Path) -> None:
    """Create class distribution plot, object size distribution plot, and sample GT visualizations."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11})

    # 1. Class distribution across splits
    classes = [VISDRONE_CLASSES[i] for i in range(10)]
    df_cls = pd.DataFrame({
        split: [all_stats[split]["class_counts"].get(c, 0) for c in classes]
        for split in ["train", "val", "test"]
    }, index=classes)

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=220)
    x = np.arange(len(classes))
    width = 0.27
    colors = ["#2563eb", "#10b981", "#f59e0b"]
    for idx, split in enumerate(["train", "val", "test"]):
        bars = ax.bar(x + (idx - 1) * width, df_cls[split], width=width, label=split.capitalize(), color=colors[idx], edgecolor="black", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(f"{int(h):,}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_ylabel("Number of Valid Annotations")
    ax.set_title("VisDrone2019-DET Class Distribution Across Train, Validation, and Test Splits")
    ax.set_ylim(0, df_cls.values.max() * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(graphs_dir / "dataset_class_distribution.png", dpi=250)
    plt.close(fig)

    # 2. Bounding box area breakdown (Small < 32^2, Medium 32^2-96^2, Large >= 96^2 at 640x640)
    size_rows = []
    for split in ["train", "val", "test"]:
        areas = np.array(all_stats[split]["areas_640_px"])
        total = max(len(areas), 1)
        small = int(np.sum(areas < 32 * 32))
        medium = int(np.sum((areas >= 32 * 32) & (areas < 96 * 96)))
        large = int(np.sum(areas >= 96 * 96))
        size_rows.append({
            "Split": split.capitalize(),
            "Small (<32x32 px)": 100.0 * small / total,
            "Medium (32x32 to 96x96 px)": 100.0 * medium / total,
            "Large (>=96x96 px)": 100.0 * large / total,
        })
    df_sizes = pd.DataFrame(size_rows).set_index("Split")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=220)
    df_sizes.plot(kind="bar", stacked=True, ax=ax1, color=["#ef4444", "#3b82f6", "#22c55e"], edgecolor="black", linewidth=0.5)
    ax1.set_title("Object Scale Distribution at 640x640 Resolution")
    ax1.set_ylabel("Percentage of Objects (%)")
    ax1.set_xticklabels(df_sizes.index, rotation=0)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=9)
    for c_idx, col in enumerate(df_sizes.columns):
        bottom = df_sizes.iloc[:, :c_idx].sum(axis=1)
        for r_idx, val in enumerate(df_sizes[col]):
            if val >= 5.0:
                ax1.text(r_idx, bottom.iloc[r_idx] + val / 2, f"{val:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    test_areas = np.array(all_stats["test"]["areas_640_px"])
    ax2.hist(np.sqrt(np.clip(test_areas, 1, None)), bins=50, color="#6366f1", alpha=0.85, edgecolor="black", linewidth=0.4)
    ax2.axvline(32, color="#ef4444", linestyle="--", linewidth=1.8, label="Small threshold (32 px)")
    ax2.axvline(96, color="#16a34a", linestyle="--", linewidth=1.8, label="Medium threshold (96 px)")
    ax2.set_title("Test Split Object Size Histogram (sqrt(area) at 640x640)")
    ax2.set_xlabel("Equivalent Box Side Length (pixels at 640x640)")
    ax2.set_ylabel("Object Count")
    ax2.set_xlim(0, 160)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(graphs_dir / "dataset_object_size_distribution.png", dpi=250)
    plt.close(fig)

    # 3. Visualize 6 diverse sample training/validation ground-truth images
    rng = random.Random(SEED)
    val_imgs = sorted((dataset_dir / "images" / "val").glob("*.jpg"))
    sample_imgs = rng.sample(val_imgs, min(6, len(val_imgs)))
    palette = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=200)
    for ax, img_path in zip(axes.flat, sample_imgs):
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        ih, iw = img.shape[:2]
        lbl_path = dataset_dir / "labels" / "val" / f"{img_path.stem}.txt"
        n_boxes = 0
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls_id, xc, yc, wn, hn = map(float, line.split())
                cls_id = int(cls_id)
                x1 = int((xc - wn / 2) * iw)
                y1 = int((yc - hn / 2) * ih)
                x2 = int((xc + wn / 2) * iw)
                y2 = int((yc + hn / 2) * ih)
                color = tuple(int(c * 255) for c in palette[cls_id][:3])
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                n_boxes += 1
        ax.imshow(img)
        ax.set_title(f"{img_path.name} ({n_boxes} objects)", fontsize=10)
        ax.axis("off")

    fig.suptitle("Sample VisDrone Validation Images with Ground-Truth Bounding Boxes", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(graphs_dir / "dataset_sample_gt_grid.png", dpi=220)
    plt.close(fig)


def create_stratified_train_subset(yolo_root: Path, subset_size: int, seed: int = SEED) -> dict:
    """Create a deterministic stratified training subset preserving rare-class representation."""
    train_img_dir = yolo_root / "images" / "train"
    train_lbl_dir = yolo_root / "labels" / "train"
    img_files = sorted(train_img_dir.glob("*.jpg"))
    if subset_size <= 0 or subset_size >= len(img_files):
        return {"used": False, "num_images": len(img_files)}

    rng = random.Random(seed)
    # Assign each image to its rarest present class so minority classes are proportionally protected
    img_classes: dict[Path, set[int]] = {}
    global_counts = Counter()
    for img_path in img_files:
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        present = set()
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = int(float(line.split()[0]))
                    present.add(c)
                    global_counts[c] += 1
        img_classes[img_path] = present

    buckets: dict[int, list[Path]] = defaultdict(list)
    for img_path, present in img_classes.items():
        if not present:
            buckets[-1].append(img_path)
        else:
            rarest_cls = min(present, key=lambda c: global_counts[c])
            buckets[rarest_cls].append(img_path)

    selected: list[Path] = []
    ratio = subset_size / len(img_files)
    for cls_id, paths in sorted(buckets.items()):
        paths_shuffled = list(paths)
        rng.shuffle(paths_shuffled)
        take = max(1, int(round(len(paths_shuffled) * ratio)))
        selected.extend(paths_shuffled[:take])

    # Adjust exact count to subset_size deterministically
    selected_set = set(selected)
    if len(selected_set) > subset_size:
        selected_list = sorted(selected_set)
        rng.shuffle(selected_list)
        selected = sorted(selected_list[:subset_size])
    elif len(selected_set) < subset_size:
        remaining = [p for p in img_files if p not in selected_set]
        rng.shuffle(remaining)
        selected = sorted(list(selected_set) + remaining[: subset_size - len(selected_set)])
    else:
        selected = sorted(selected_set)

    subset_file = yolo_root / f"train_subset_{subset_size}.txt"
    subset_file.write_text("\n".join(f"./images/train/{p.name}" for p in selected) + "\n", encoding="utf-8")

    subset_cls_counts = Counter()
    subset_boxes = 0
    for p in selected:
        lbl_path = train_lbl_dir / f"{p.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = int(float(line.split()[0]))
                    subset_cls_counts[VISDRONE_CLASSES[c]] += 1
                    subset_boxes += 1

    return {
        "used": True,
        "subset_file": subset_file.name,
        "num_images": len(selected),
        "fraction_of_official_train": round(len(selected) / len(img_files), 4),
        "valid_annotations": subset_boxes,
        "class_counts": dict(subset_cls_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VisDrone2019-DET dataset in YOLO format.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "datasets")
    parser.add_argument("--train-subset-size", type=int, default=2500,
                        help="Stratified training subset size (0 or >=6471 uses full train split).")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    raw_root = dataset_root / "VisDrone_raw"
    yolo_root = dataset_root / "VisDrone"

    raw_root.mkdir(parents=True, exist_ok=True)
    yolo_root.mkdir(parents=True, exist_ok=True)

    all_stats = {}
    for split, url in VISDRONE_URLS.items():
        zip_path = raw_root / Path(url).name
        download_file(url, zip_path)
        extracted_dir = extract_zip(zip_path, raw_root, VISDRONE_RAW_FOLDERS[split])
        all_stats[split] = convert_split(extracted_dir, yolo_root, split)

    leakage = check_leakage(all_stats)
    print("\n=== DATA LEAKAGE CHECK ===")
    print(json.dumps(leakage, indent=2))
    if leakage["leakage_detected"]:
        raise RuntimeError("Data leakage detected between dataset splits!")

    subset_info = create_stratified_train_subset(yolo_root, args.train_subset_size, seed=SEED)
    train_entry = subset_info["subset_file"] if subset_info.get("used") else "images/train"

    # Write configs/data.yaml (pointing to the prepared dataset path)
    data_yaml = {
        "path": str(yolo_root),
        "train": train_entry,
        "val": "images/val",
        "test": "images/test",
        "names": VISDRONE_CLASSES,
    }
    data_yaml_path = project_dir / "configs" / "data.yaml"
    data_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    print(f"[SAVED] {data_yaml_path}")

    # Save structured statistics
    summary_rows = []
    serializable_stats = {"seed": SEED, "leakage_check": leakage, "train_subset": subset_info, "splits": {}}
    for split, st in all_stats.items():
        areas = np.array(st["areas_640_px"])
        small = int(np.sum(areas < 32 * 32))
        medium = int(np.sum((areas >= 32 * 32) & (areas < 96 * 96)))
        large = int(np.sum(areas >= 96 * 96))
        total = len(areas)
        split_summary = {
            "num_images": st["num_images"],
            "images_with_annotations": st["images_with_annotations"],
            "images_empty_after_filter": st["images_empty_after_filter"],
            "raw_annotations": st["raw_annotations"],
            "valid_annotations": st["valid_annotations"],
            "skipped_ignored_region_score0": st["skipped_ignored_region_score0"],
            "skipped_ignored_category": st["skipped_ignored_category"],
            "skipped_invalid_bbox": st["skipped_invalid_bbox"],
            "skipped_malformed": st["skipped_malformed"],
            "small_objects_640": small,
            "medium_objects_640": medium,
            "large_objects_640": large,
            "small_ratio_pct": round(100.0 * small / max(total, 1), 2),
            "median_area_orig_px": round(float(np.median(st["areas_orig_px"])) if total else 0.0, 2),
            "median_area_640_px": round(float(np.median(areas)) if total else 0.0, 2),
            "class_counts": dict(st["class_counts"]),
        }
        serializable_stats["splits"][split] = split_summary
        summary_rows.append({"split": split, **{k: v for k, v in split_summary.items() if k != "class_counts"}})

    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "dataset_stats.json").write_text(json.dumps(serializable_stats, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(results_dir / "dataset_stats.csv", index=False)

    # Class distribution CSV
    cls_rows = []
    for cid, cname in VISDRONE_CLASSES.items():
        cls_rows.append({
            "class_id": cid,
            "class_name": cname,
            "train": all_stats["train"]["class_counts"].get(cname, 0),
            "val": all_stats["val"]["class_counts"].get(cname, 0),
            "test": all_stats["test"]["class_counts"].get(cname, 0),
        })
    pd.DataFrame(cls_rows).to_csv(results_dir / "dataset_class_distribution.csv", index=False)

    generate_dataset_visuals(
        yolo_root,
        all_stats,
        results_dir / "graphs",
        results_dir / "detection_samples" / "ground_truth",
    )

    print("\n=== DATASET SUMMARY ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\n=== CLASS DISTRIBUTION ===")
    print(pd.DataFrame(cls_rows).to_string(index=False))


if __name__ == "__main__":
    main()
