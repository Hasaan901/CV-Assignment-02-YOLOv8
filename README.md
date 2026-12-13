# Small Object Detection Using YOLOv8 – Baseline vs Fine-Tuned Model

- **Student:** Hasaan Ahmad (`F2023376068`)
- **Course:** AI 375 – Computer Vision (Assignment 02)
- **Due Date:** December 20, 2026 | **Total Marks:** 10
- **Repository:** [https://github.com/Hasaan901/CV-Assignment-02-YOLOv8](https://github.com/Hasaan901/CV-Assignment-02-YOLOv8)

## Project Objective
This project experimentally investigates whether domain fine-tuning `YOLOv8n` on the aerial **VisDrone2019-DET** benchmark improves small-object detection compared with the original COCO-pretrained `YOLOv8n` baseline (`yolov8n.pt`) under identical resolution (`640×640`), NMS settings, hardware, and unseen test-dev images.

## Dataset & Preprocessing
- **Official Sources:**
  - [VisDrone/VisDrone-Dataset (GitHub)](https://github.com/VisDrone/VisDrone-Dataset)
  - [VisDrone Dataset (Kaggle)](https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data)
- **Split Sizes (Random Seed = `42`):**

| Split | Official Images | Used in Experiment | Valid Annotations | Ignored Regions (`score=0`) | Small Objects (`<32×32 px @ 640`) |
|---|---:|---:|---:|---:|---:|
| Train | 6,471 | 2,500 (Stratified) | 343,197 (`132,224` subset) | 10,345 | 90.54% |
| Validation | 548 | 548 (100%) | 38,759 | 1,410 | 92.44% |
| Test-Dev | 1,610 | 1,610 (100%) | 75,101 | 2,445 | 93.19% |

- **Preprocessing (`src/prepare_dataset.py`):** Removed ignored regions (`score == 0`), filtered non-target categories (`0`, `11`), discarded invalid/zero-area boxes (`8` train, `1` test), normalized coordinates to YOLO format, verified **zero filename or MD5 overlap** across splits, and created a deterministic stratified `2,500`-image training subset (`train_subset_2500.txt`, `38.63%` of official train) justified by fanless Apple M4 Air training latency (`~4.5 min/epoch` full vs `~1.7 min/epoch` subset).

## Fair Class-Mapping Methodology
Because COCO (`80` classes) and VisDrone (`10` classes) define incompatible class IDs (`van`, `tricycle`, and `awning-tricycle` have no COCO counterparts, while VisDrone splits humans into `pedestrian` and `people`), both models are evaluated on **6 shared canonical categories**:

| Shared ID | Shared Label | COCO Class ID(s) | VisDrone Class ID(s) |
|---:|---|---|---|
| 0 | `person` | `0: person` | `0: pedestrian`, `1: people` |
| 1 | `bicycle` | `1: bicycle` | `2: bicycle` |
| 2 | `car` | `2: car` | `3: car` |
| 3 | `motorcycle` | `3: motorcycle` | `9: motor` |
| 4 | `bus` | `5: bus` | `8: bus` |
| 5 | `truck` | `7: truck` | `5: truck` |

In addition, the fine-tuned model is evaluated across all **10 native VisDrone categories**.

## Environment & Key Dependencies
- **Hardware:** Apple MacBook Air M4 (10 cores, 16 GB unified memory, Apple MPS)
- **OS & Python:** macOS 26.5.2 (arm64), Python `3.14.6`, Random Seed `42`
- **Core Packages:** `ultralytics==8.4.236`, `torch==2.15.0`, `torchvision==0.29.2`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, `pandas==2.3.3`, `matplotlib==3.11.1`, `seaborn==0.13.2`, `pyyaml==6.0.3`, `nbconvert==7.18.0`, `reportlab==5.0.1`, `python-docx==1.2.0`

## Reproduction Commands
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download, convert, verify leakage, and generate configs/data.yaml
python src/prepare_dataset.py

# 3. Evaluate COCO-pretrained YOLOv8n baseline on VisDrone test-dev
python src/evaluate_baseline.py

# 4. Fine-tune YOLOv8n (AdamW, lr0=0.001, batch=16, imgsz=640, epochs=25, seed=42)
python src/train.py

# 5. Evaluate fine-tuned best.pt (Shared 6-Class + Full 10-Class)
python src/evaluate_finetuned.py

# 6. Build comparison tables and publication-quality visualizations
python src/compare_results.py

# 7. Execute Jupyter Notebook end-to-end
jupyter nbconvert --to notebook --execute --inplace CV_Assignment_02_F2023376068.ipynb

# 8. Real-time object detection demo (webcam / RTSP / video file)
python src/realtime_demo.py --source 0 --display --duration 18
python src/realtime_demo.py --source path/to/video.mp4 --output demo/detection_demo.mp4 --duration 18
```

> **Demo Video Transparency Note:** Because live camera access to an outdoor aerial street scene was unavailable, `demo/detection_demo.mp4` (`18.0 s`, `24 FPS`, H.264, `136.46` mean measured FPS, `9,761` detections) was recorded by streaming consecutive aerial drone frames from VisDrone test-dev sequence `9999938` through `src/realtime_demo.py` using `weights/best.pt`.

## Experimental Results (1,610 Test-Dev Images, `640×640`, Apple M4 MPS)

| Metric (6 Shared Categories) | Baseline YOLOv8n | Fine-Tuned YOLOv8n | Difference | Rel. Change |
|---|---:|---:|---:|---:|
| Precision | 0.22392 | **0.44852** | +0.22460 | +100.30% |
| Recall | 0.07414 | **0.29174** | +0.21760 | +293.50% |
| mAP@0.5 | 0.05617 | **0.26844** | +0.21227 | +377.91% |
| mAP@0.5:0.95 | 0.03009 | **0.15058** | +0.12049 | +400.43% |
| Small-Object Precision (`<32×32 px`) | 0.19563 | **0.39285** | +0.19722 | +100.81% |
| Small-Object Recall (`<32×32 px`) | 0.05337 | **0.24659** | +0.19322 | +362.04% |
| Small-Object mAP@0.5 (`<32×32 px`) | 0.04381 | **0.21541** | +0.17160 | +391.69% |
| Small-Object mAP@0.5:0.95 | 0.02108 | **0.11007** | +0.08899 | +422.15% |
| Med/Large mAP@0.5 (`>=32×32 px`) | 0.27509 | **0.58685** | +0.31176 | +113.33% |
| Inference Time (ms, batch=1) | **8.013** | 13.080 | +5.067 | +63.23% |
| FPS (batch=1) | **124.79** | 76.46 | -48.33 | -38.73% |
| Inference Time (ms, batch=16) | **8.590** | 8.665 | +0.075 | +0.87% |
| FPS (batch=16) | **116.42** | 115.40 | -1.02 | -0.88% |

- **Full 10-Class VisDrone Test-Dev (Fine-Tuned):** Precision `0.34339`, Recall `0.25625`, mAP@0.5 `0.21760`, mAP@0.5:0.95 `0.12028`.

## Project Structure
```text
CV_Assignment_02_F2023376068/
├── CV_Assignment_02_F2023376068.ipynb
├── CV_Assignment_02_F2023376068.pdf
├── CV_Assignment_02_F2023376068.docx
├── README.txt
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data.yaml
│   └── training_config.yaml
├── src/
│   ├── eval_utils.py
│   ├── prepare_dataset.py
│   ├── evaluate_baseline.py
│   ├── train.py
│   ├── evaluate_finetuned.py
│   ├── compare_results.py
│   └── realtime_demo.py
├── weights/
│   └── best.pt
├── results/
│   ├── baseline_metrics.csv
│   ├── finetuned_metrics.csv
│   ├── comparison.csv
│   ├── training_logs/
│   ├── graphs/
│   └── detection_samples/
│       ├── ground_truth/
│       ├── baseline/
│       ├── finetuned/
│       └── comparisons/
└── demo/
    └── detection_demo.mp4
```

## Known Limitations
- `640×640` resizing restricts recall on sub-10-pixel aerial targets (`median box area = 96.97 px²`).
- Standard `YOLOv8n` lacks a `P2` (stride-4) feature map for ultra-small object localization.
- Fine-tuning used 25 epochs on a 2,500-image stratified subset due to fanless laptop hardware limits.
- Higher prediction density increases single-image (`batch=1`) NMS postprocessing overhead and per-image false positives in cluttered crowds.
