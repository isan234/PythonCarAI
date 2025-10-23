"""Command line interface for batch vehicle detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

from .detection import VehicleDetector
from .video_processing import process_video

SUPPORTED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def _discover_videos(inputs: Iterable[str]) -> List[Path]:
    videos: List[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for suffix in SUPPORTED_SUFFIXES:
                videos.extend(sorted(path.rglob(f"*{suffix}")))
        elif path.is_file():
            videos.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    if not videos:
        raise FileNotFoundError("No video files were found in the provided inputs")
    return videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run YOLO vehicle detection across one or more videos. The script is optimised for long "
            "recordings by only keeping incremental results on disk."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Video files or directories that should be processed. Directories are searched recursively.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where detection CSVs (and optional annotated frames) will be stored.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model checkpoint to load. Defaults to the lightweight yolov8n model.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Confidence threshold for YOLO predictions (default: 0.25).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device passed to Ultralytics (e.g. 'cpu', 'cuda:0'). Default lets the library decide.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Process every Nth frame. Increase to speed up scanning very long videos.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=0,
        help="Number of frames to skip at the start of the video to avoid corrupt warm-up frames.",
    )
    parser.add_argument(
        "--annotate-every",
        type=int,
        default=None,
        help="Render and store an annotated frame every N processed frames with detections.",
    )
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help=(
            "Override the default set of vehicle classes with a custom list. Class names must match the"
            " YOLO model's labels."
        ),
    )
    return parser


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    videos = _discover_videos(args.inputs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = VehicleDetector(
        model_path=args.model,
        confidence=args.confidence,
        device=args.device,
        classes=args.classes,
    )

    for video in videos:
        print(f"Processing {video}…")
        csv_path = process_video(
            video,
            detector,
            output_dir,
            frame_stride=args.frame_stride,
            warmup_frames=args.warmup_frames,
            annotate_every=args.annotate_every,
        )
        print(f"  → Results stored in {csv_path}")


if __name__ == "__main__":
    main()
