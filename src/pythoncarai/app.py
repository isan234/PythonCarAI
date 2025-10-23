"""Streamlit application for quick vehicle detection experiments."""

from __future__ import annotations

import csv
import itertools
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple
from zipfile import ZIP_DEFLATED, ZipFile

import streamlit as st

from .detection import VehicleDetector
from .video_processing import process_video


VEHICLE_OPTIONS = sorted(VehicleDetector.VEHICLE_CLASSES)
SUPPORTED_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


@st.cache_resource(show_spinner=False)
def _load_detector(
    model_path: str,
    confidence: float,
    device: Optional[str],
    classes: Tuple[str, ...] | None,
) -> VehicleDetector:
    """Instantiate and cache a :class:`VehicleDetector` for the current settings."""

    return VehicleDetector(
        model_path=model_path,
        confidence=confidence,
        device=device or None,
        classes=classes or None,
    )


def _preview_rows(csv_path: Path, limit: int = 200) -> List[dict[str, str]]:
    """Return a small subset of detection rows to display in the UI."""

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(itertools.islice(reader, limit))


def _collect_annotated_frames(annotation_dir: Path, stem: str) -> List[Path]:
    if not annotation_dir.exists():
        return []
    return sorted(annotation_dir.glob(f"{stem}_frame*.jpg"))


def main() -> None:
    st.set_page_config(page_title="PythonCarAI", page_icon="🚗")
    st.title("PythonCarAI Vehicle Detection")
    st.write(
        "Upload a short clip or sample frame sequence to quickly experiment with the YOLO based "
        "vehicle detector. For large CCTV archives we still recommend using the command line "
        "interface so you can queue multiple hours of footage."
    )

    with st.sidebar:
        st.header("Model settings")
        model_path = st.text_input("YOLO checkpoint", value="yolov8n.pt")
        confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.05)
        device = st.text_input("Device", value="")
        selected_classes = st.multiselect(
            "Vehicle classes",
            options=VEHICLE_OPTIONS,
            default=VEHICLE_OPTIONS,
            help="Deselect labels to skip them during inference.",
        )
        frame_stride = int(st.number_input("Frame stride", min_value=1, value=1))
        warmup_frames = int(st.number_input("Warm-up frames", min_value=0, value=0))
        annotate_every = int(st.number_input("Annotate every N frames", min_value=0, value=0))

    uploaded_video = st.file_uploader(
        "Upload a video clip", type=[suffix.lstrip(".") for suffix in SUPPORTED_SUFFIXES]
    )

    if uploaded_video is None:
        st.info("Select a video file to start.")
        return

    if st.button("Run detection"):
        with st.spinner("Running vehicle detection… this can take a while for long videos."):
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_video:
                tmp_video.write(uploaded_video.read())
                temp_path = Path(tmp_video.name)

            output_dir = Path(tempfile.mkdtemp(prefix="pythoncarai_outputs_"))

            classes_tuple: Tuple[str, ...] | None = None
            if selected_classes and set(selected_classes) != set(VEHICLE_OPTIONS):
                classes_tuple = tuple(sorted(selected_classes))

            detector = _load_detector(model_path, confidence, device.strip() or None, classes_tuple)

            csv_path = process_video(
                temp_path,
                detector,
                output_dir,
                frame_stride=frame_stride,
                warmup_frames=warmup_frames,
                annotate_every=annotate_every or None,
            )

            preview_rows = _preview_rows(csv_path)
            csv_bytes = csv_path.read_bytes()

            zip_buffer = BytesIO()
            with ZipFile(zip_buffer, "w", ZIP_DEFLATED) as zip_file:
                for file_path in output_dir.rglob("*"):
                    if file_path.is_file():
                        arcname = file_path.relative_to(output_dir)
                        zip_file.write(file_path, arcname)
            zip_bytes = zip_buffer.getvalue()

            st.success("Detection run completed!")
            st.download_button(
                "Download detections CSV",
                data=csv_bytes,
                file_name=f"{Path(uploaded_video.name).stem}_detections.csv",
                mime="text/csv",
            )

            st.download_button(
                "Download all outputs (ZIP)",
                data=zip_bytes,
                file_name=f"{Path(uploaded_video.name).stem}_pythoncarai_outputs.zip",
                mime="application/zip",
            )

            if preview_rows:
                st.subheader("Preview detections")
                st.dataframe(preview_rows, use_container_width=True)
            else:
                st.warning("No vehicles were detected in the processed frames.")

            if annotate_every:
                st.subheader("Annotated frames")
                annotation_dir = output_dir / "annotated_frames"
                frames = _collect_annotated_frames(annotation_dir, Path(uploaded_video.name).stem)
                if frames:
                    st.image([str(frame) for frame in frames[:10]], caption=[frame.name for frame in frames[:10]])
                else:
                    st.info("No annotated frames were generated.")

            temp_path.unlink(missing_ok=True)
            shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover - Streamlit executes this script directly
    main()

