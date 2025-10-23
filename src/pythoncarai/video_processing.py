"""High level tooling to process long videos and emit vehicle detections."""

from __future__ import annotations

import csv
import os
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

import cv2

from .detection import Detection, VehicleDetector


class CSVDetectionWriter:
    """Stream detections into a CSV file to keep memory usage constant."""

    FIELDNAMES = [
        "video_path",
        "frame_index",
        "timestamp_s",
        "label",
        "confidence",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
    ]

    def __init__(self, output_file: Path) -> None:
        self.output_file = output_file
        self._file = open(output_file, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()

    def write(self, video_path: Path, frame_index: int, timestamp: float, detection: Detection) -> None:
        row = asdict(detection)
        row.update(
            {
                "video_path": str(video_path),
                "frame_index": frame_index,
                "timestamp_s": round(timestamp, 4),
            }
        )
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "CSVDetectionWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def process_video(
    video_path: str | os.PathLike[str],
    detector: VehicleDetector,
    output_dir: str | os.PathLike[str],
    *,
    frame_stride: int = 1,
    warmup_frames: int = 0,
    annotate_every: Optional[int] = None,
    annotation_dirname: str = "annotated_frames",
) -> Path:
    """Process a single video and return the path to the CSV file with detections.

    Parameters
    ----------
    video_path:
        Path to the video file that should be analysed.
    detector:
        Instance of :class:`VehicleDetector` that will run inference.
    output_dir:
        Directory where all outputs (CSV and optional annotated frames) will be saved.
    frame_stride:
        Only every ``frame_stride`` frame will be processed. Use this to speed up
        very long videos when per-frame recall is not required.
    warmup_frames:
        Skip the first ``warmup_frames`` frames. Some CCTV systems produce corrupt
        first frames when a stream starts.
    annotate_every:
        When provided, every Nth processed frame with detections will be rendered with
        bounding boxes and stored under ``annotation_dirname``.
    annotation_dirname:
        Name of the directory (within ``output_dir``) that will contain annotations.
    """

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{video_path.stem}_detections.csv"
    annotation_dir = output_dir / annotation_dirname
    if annotate_every is not None:
        annotation_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    with CSVDetectionWriter(csv_path) as writer:
        frame_index = -1
        processed_frames = 0
        annotated_count = 0

        while True:
            success, frame = cap.read()
            if not success:
                break
            frame_index += 1
            if frame_index < warmup_frames:
                continue
            if frame_stride > 1 and (frame_index - warmup_frames) % frame_stride != 0:
                continue

            processed_frames += 1
            detections = detector.detect(frame)
            if not detections:
                continue

            timestamp = frame_index / fps
            for detection in detections:
                writer.write(video_path, frame_index, timestamp, detection)

            if annotate_every is not None and processed_frames % annotate_every == 0:
                annotated_count += 1
                annotated_path = annotation_dir / f"{video_path.stem}_frame{frame_index}.jpg"
                _draw_annotations(frame, detections)
                cv2.imwrite(str(annotated_path), frame)

    cap.release()
    return csv_path


def _draw_annotations(frame, detections: Iterable[Detection]) -> None:
    for detection in detections:
        xmin, ymin, xmax, ymax = map(int, detection.as_bbox())
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        label = f"{detection.label}:{detection.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (xmin, max(ymin - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
