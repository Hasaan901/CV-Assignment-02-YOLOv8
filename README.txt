================================================================================
AI 375 - COMPUTER VISION | ASSIGNMENT 02
Small Object Detection Using YOLOv8 - Baseline vs Fine-Tuned Model
================================================================================

Student Name : Hasaan Ahmad
Student ID   : F2023376068
Course       : AI 375 - Computer Vision
Due Date     : December 20, 2026
Total Marks  : 10
GitHub Repo  : https://github.com/Hasaan901/CV-Assignment-02-YOLOv8

1. PROJECT OBJECTIVE
--------------------
Experimentally investigate whether fine-tuning YOLOv8n on the aerial VisDrone
object detection dataset improves small-object detection compared with the
original COCO-pretrained YOLOv8n baseline under identical image resolution
(640x640), hardware, NMS settings, and unseen test-dev images.

2. DATASET SOURCE LINKS & SPLIT SIZES
-------------------------------------
Official Sources:
  - GitHub : https://github.com/VisDrone/VisDrone-Dataset
  - Kaggle : https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data
  - Automated Mirror (Ultralytics VisDrone2019-DET assets):
      VisDrone2019-DET-train.zip, VisDrone2019-DET-val.zip, VisDrone2019-DET-test-dev.zip

Official Split Sizes & Used Subset:
  - Train (Official) : 6,471 images | 343,197 valid annotations (90.54% small <32x32 px)
  - Train (Used)     : 2,500 stratified images (train_subset_2500.txt, 38.63% of train,
                       132,224 valid annotations, seed=42 preserving all 10 classes)
    Justification: Full 6,471-image training on fanless Apple M4 Air averaged ~4.5 min/epoch
    (~3.75 hours for 50 epochs). A stratified 2,500-image subset trained for 25 epochs
    (~1.7 min/epoch) enabled full cosine-LR convergence while preserving rare classes.
  - Validation (Used): 548 images (100% official) | 38,759 valid annotations (92.44% small)
  - Test-Dev (Used)  : 1,610 images (100% official) | 75,101 valid annotations (93.19% small)

3. PREPROCESSING STEPS
----------------------
Implemented in src/prepare_dataset.py (Random Seed = 42):
  1. Parsed raw VisDrone annotations (<x,y,w,h,score,category,truncation,occlusion>).
  2. Filtered ignored regions where score == 0 (10,345 train, 1,410 val, 2,445 test).
  3. Filtered non-target categories (0=ignored region, 11=others); mapped 1..10 -> 0..9.
  4. Removed invalid/zero-area boxes (8 train, 1 test) and clamped boxes to image bounds.
  5. Normalized bounding boxes to YOLO format (cls xc yc w h).
  6. Verified zero data leakage across splits via filename and MD5 checksum comparisons
     (0 filename overlaps, 0 MD5 overlaps).
  7. Generated configs/data.yaml and dataset exploration charts.

4. CLASS-MAPPING METHODOLOGY (BASELINE VS FINE-TUNED)
----------------------------------------------------
COCO-pretrained yolov8n.pt predicts 80 COCO classes, whereas VisDrone defines 10
aerial classes (pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor). Direct class-ID comparison is invalid because COCO
lacks van, tricycle, and awning-tricycle and does not distinguish pedestrian vs people.

Fair 6-Category Shared Semantic Mapping:
  Shared 0: person     <- COCO person (0)     | VisDrone pedestrian (0), people (1)
  Shared 1: bicycle    <- COCO bicycle (1)    | VisDrone bicycle (2)
  Shared 2: car        <- COCO car (2)        | VisDrone car (3)
  Shared 3: motorcycle <- COCO motorcycle (3) | VisDrone motor (9)
  Shared 4: bus        <- COCO bus (5)        | VisDrone bus (8)
  Shared 5: truck      <- COCO truck (7)      | VisDrone truck (5)

In addition to this apples-to-apples 6-class comparison, the fine-tuned model is
also evaluated on the complete 10-class VisDrone2019-DET-test-dev benchmark.

5. EXECUTION ENVIRONMENT & LIBRARIES
------------------------------------
- Hardware       : Apple MacBook Air (M4, 10 cores, 16 GB Unified Memory, MPS)
- OS             : macOS 26.5.2 (arm64)
- Python Version : 3.14.6
- Random Seed    : 42 (Python, NumPy, PyTorch, Ultralytics deterministic=True)
- Key Libraries  :
    ultralytics==8.4.236, torch==2.15.0, torchvision==0.29.2,
    opencv-python==5.1.0.95, numpy==2.5.5, pandas==2.3.3,
    matplotlib==3.11.1, seaborn==0.13.2, pillow==12.3.0, pyyaml==6.0.3,
    scipy==1.18.0, tqdm==4.69.0, nbformat==5.11.1, nbconvert==7.18.0,
    jupyter==1.1.1, python-docx==1.2.0, reportlab==5.0.1, pymupdf==2.2

6. REPRODUCIBILITY COMMANDS
---------------------------
Installation:
  pip install -r requirements.txt

Dataset Preparation:
  python src/prepare_dataset.py

Baseline Evaluation:
  python src/evaluate_baseline.py

Fine-Tuning (YOLOv8n, AdamW, lr0=0.001, batch=16, imgsz=640, epochs=25, seed=42):
  python src/train.py

Fine-Tuned Evaluation (Shared 6-Class + Full 10-Class):
  python src/evaluate_finetuned.py

Comparison Tables & Visualizations:
  python src/compare_results.py

Jupyter Notebook Execution:
  jupyter nbconvert --to notebook --execute --inplace CV_Assignment_02_F2023376068.ipynb

Real-Time Detection Demo:
  Live Webcam     : python src/realtime_demo.py --source 0 --display --duration 18
  RTSP/Video File : python src/realtime_demo.py --source <video_or_stream> --output demo/detection_demo.mp4 --duration 18

  Note on demo/detection_demo.mp4: Because live camera access to an outdoor aerial
  traffic scene was unavailable in this environment, demo/detection_demo.mp4 (18.0 s,
  24 FPS, H.264, 136.46 mean measured FPS, 9,761 detections) was recorded by streaming
  consecutive aerial frames from VisDrone test-dev sequence 9999938 through
  src/realtime_demo.py using weights/best.pt.

7. ACTUAL EXPERIMENTAL RESULTS (1,610 TEST-DEV IMAGES, 640x640, MPS)
--------------------------------------------------------------------
Shared 6-Category Comparison:
  Metric                             | Baseline | Fine-Tuned | Difference | Rel Change
  Precision                          | 0.22392  | 0.44852    | +0.22460   | +100.30%
  Recall                             | 0.07414  | 0.29174    | +0.21760   | +293.50%
  mAP@0.5                            | 0.05617  | 0.26844    | +0.21227   | +377.91%
  mAP@0.5:0.95                       | 0.03009  | 0.15058    | +0.12049   | +400.43%
  Small-Object Precision (<32x32 px) | 0.19563  | 0.39285    | +0.19722   | +100.81%
  Small-Object Recall (<32x32 px)    | 0.05337  | 0.24659    | +0.19322   | +362.04%
  Small-Object mAP@0.5 (<32x32 px)   | 0.04381  | 0.21541    | +0.17160   | +391.69%
  Small-Object mAP@0.5:0.95          | 0.02108  | 0.11007    | +0.08899   | +422.15%
  Med/Large mAP@0.5 (>=32x32 px)     | 0.27509  | 0.58685    | +0.31176   | +113.33%
  Inference Time (ms, batch=1)       | 8.013    | 13.080     | +5.067     | +63.23%
  FPS (batch=1)                      | 124.79   | 76.46      | -48.33     | -38.73%
  Inference Time (ms, batch=16)      | 8.590    | 8.665      | +0.075     | +0.87%
  FPS (batch=16)                     | 116.42   | 115.40     | -1.02      | -0.88%

Full 10-Class VisDrone Test-Dev (Fine-Tuned YOLOv8n):
  Precision = 0.34339 | Recall = 0.25625 | mAP@0.5 = 0.21760 | mAP@0.5:0.95 = 0.12028

8. PROJECT DIRECTORY STRUCTURE
------------------------------
CV_Assignment_02_F2023376068/
|-- CV_Assignment_02_F2023376068.ipynb
|-- CV_Assignment_02_F2023376068.pdf
|-- CV_Assignment_02_F2023376068.docx
|-- README.txt
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- configs/
|   |-- data.yaml
|   |-- training_config.yaml
|-- src/
|   |-- eval_utils.py
|   |-- prepare_dataset.py
|   |-- evaluate_baseline.py
|   |-- train.py
|   |-- evaluate_finetuned.py
|   |-- compare_results.py
|   |-- realtime_demo.py
|-- weights/
|   |-- best.pt
|-- results/
|   |-- baseline_metrics.csv
|   |-- finetuned_metrics.csv
|   |-- comparison.csv
|   |-- training_logs/
|   |-- graphs/
|   |-- detection_samples/
|       |-- ground_truth/
|       |-- baseline/
|       |-- finetuned/
|       |-- comparisons/
|-- demo/
    |-- detection_demo.mp4

9. KNOWN LIMITATIONS
--------------------
- 640x640 input resizing degrades sub-10-pixel object localization and recall.
- Standard YOLOv8n lacks a high-resolution P2 (stride-4) detection head.
- Training ran for 25 epochs on a 2,500-image stratified subset due to fanless
  Apple M4 laptop hardware constraints.
- Higher prediction density increases single-image NMS latency (batch=1) and
  per-image false positives in crowded clusters.
- Fine-grained VisDrone classes (pedestrian vs people, car vs van, bicycle vs
  tricycle) remain prone to confusion at aerial scale.
