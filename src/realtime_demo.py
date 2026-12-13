"""Real-time object detection script supporting live webcam, camera streams, and video files."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from eval_utils import select_device

VISDRONE_COLORS = [
    (59, 130, 246),   # pedestrian
    (16, 185, 129),   # people
    (245, 158, 11),   # bicycle
    (239, 68, 68),    # car
    (168, 85, 247),   # van
    (6, 182, 212),    # truck
    (236, 72, 153),   # tricycle
    (132, 204, 22),   # awning-tricycle
    (249, 115, 22),   # bus
    (99, 102, 241),   # motor
]


def parse_source(src: str) -> int | str:
    """Convert numeric string (e.g., '0') to webcam index; otherwise return stream/file path."""
    return int(src) if src.isdigit() else src


def draw_detections_with_hud(
    frame: np.ndarray,
    result,
    fps_value: float,
    model_names: dict[int, str],
) -> np.ndarray:
    """Render bounding boxes, class labels, confidence scores, and FPS HUD onto a frame."""
    annotated = frame.copy()
    det_count = 0

    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        det_count = len(xyxy)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = map(int, box)
            rgb = VISDRONE_COLORS[cls_id % len(VISDRONE_COLORS)]
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, 2)
            label = f"{model_names.get(cls_id, str(cls_id))} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            y_text = max(y1 - 4, th + 4)
            cv2.rectangle(annotated, (x1, y_text - th - 4), (x1 + tw + 4, y_text + 2), bgr, -1)
            cv2.putText(annotated, label, (x1 + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Top-left FPS & detection HUD
    hud_text = f"YOLOv8n VisDrone | FPS: {fps_value:5.1f} | Objects: {det_count}"
    (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(annotated, (10, 10), (22 + hw, 24 + hh), (15, 23, 42), -1)
    cv2.putText(annotated, hud_text, (16, 18 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (52, 211, 153), 2, cv2.LINE_AA)
    return annotated


def run_realtime_detection(
    weights_path: Path,
    source: int | str,
    output_path: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.65,
    max_duration: float = 18.0,
    display: bool = False,
) -> dict:
    """Run live/streamed detection, render FPS HUD, and save MP4 demonstration output."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights_path}")

    device = select_device()
    model = YOLO(str(weights_path))
    names = model.names

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = float(src_fps) if (src_fps and 5.0 <= src_fps <= 60.0) else 24.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize VideoWriter at {output_path}")

    # Warm-up inference on a dummy frame
    dummy = np.zeros((height, width, 3), dtype=np.uint8)
    _ = model.predict(source=dummy, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)

    frame_count = 0
    total_detections = 0
    fps_list = []
    start_wall = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            res = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, max_det=300, device=device, verbose=False)[0]
            dt = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / dt
            fps_list.append(inst_fps)
            smooth_fps = float(np.mean(fps_list[-15:]))

            if res.boxes is not None:
                total_detections += len(res.boxes)

            annotated = draw_detections_with_hud(frame, res, smooth_fps, names)
            writer.write(annotated)
            frame_count += 1

            if display:
                cv2.imshow("YOLOv8n VisDrone Real-Time Detection (press 'q' to stop)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Stop once output video duration reaches max_duration
            if max_duration > 0 and (frame_count / out_fps) >= max_duration:
                break
    finally:
        wall_elapsed = time.perf_counter() - start_wall
        cap.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    return {
        "weights": str(weights_path),
        "source": str(source),
        "device": device,
        "output_video": str(output_path),
        "frames_processed": frame_count,
        "output_fps": round(out_fps, 2),
        "output_duration_sec": round(frame_count / out_fps, 2),
        "wall_elapsed_sec": round(wall_elapsed, 2),
        "mean_measured_fps": round(float(np.mean(fps_list)) if fps_list else 0.0, 2),
        "total_detections": total_detections,
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Real-time YOLOv8n VisDrone object detection demo.")
    parser.add_argument("--weights", type=Path, default=project_dir / "weights" / "best.pt")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (e.g., 0), RTSP/HTTP stream URL, or video file path.")
    parser.add_argument("--output", type=Path, default=project_dir / "demo" / "detection_demo.mp4")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--duration", type=float, default=18.0, help="Target recorded video duration in seconds (15-20s).")
    parser.add_argument("--display", action="store_true", help="Display live OpenCV window while recording.")
    args = parser.parse_args()

    stats = run_realtime_detection(
        weights_path=args.weights.resolve(),
        source=parse_source(args.source),
        output_path=args.output.resolve(),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_duration=args.duration,
        display=args.display,
    )
    print("[DEMO COMPLETE]", stats)


if __name__ == "__main__":
    main()
