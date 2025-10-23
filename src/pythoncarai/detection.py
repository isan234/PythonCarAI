"""Vehicle detection utilities built on top of Ultralytics YOLO models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - import guard for optional dependency
    raise ImportError(
        "ultralytics must be installed to use VehicleDetector. Install it with 'pip install ultralytics'."
    ) from exc


@dataclass
class Detection:
    """Single model prediction for a vehicle."""

    label: str
    confidence: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def as_bbox(self) -> tuple[float, float, float, float]:
        """Return (xmin, ymin, xmax, ymax)."""

        return self.xmin, self.ymin, self.xmax, self.ymax


class VehicleDetector:
    """Wrap a YOLO model and filter detections down to vehicles only."""

    # Based on the COCO dataset class names used by the YOLO family.
    VEHICLE_CLASSES = {
        "car",
        "bus",
        "truck",
        "motorbike",
        "bicycle",
        "scooter",
        "train",
    }

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        device: Optional[str] = None,
        classes: Optional[Iterable[str]] = None,
    ) -> None:
        """Create a detector.

        Parameters
        ----------
        model_path:
            Path to the YOLO checkpoint (anything accepted by :class:`ultralytics.YOLO`).
        confidence:
            Minimum confidence threshold to keep predictions.
        device:
            Device identifier understood by PyTorch/Ultralytics (e.g. "cpu", "cuda:0").
        classes:
            Optional iterable with class names that should be treated as vehicles. When omitted,
            :data:`VEHICLE_CLASSES` is used.
        """

        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device
        self.allowed_classes = set(classes) if classes is not None else set(self.VEHICLE_CLASSES)
        model_names = set(self.model.names.values())
        missing = self.allowed_classes - model_names
        if missing:
            raise ValueError(
                "The YOLO model does not contain the requested classes: " + ", ".join(sorted(missing))
            )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on a single frame.

        Parameters
        ----------
        frame:
            A BGR image (as read by OpenCV).

        Returns
        -------
        list of :class:`Detection`
            All vehicle predictions that passed the configured threshold.
        """

        results = self.model.predict(
            frame,
            conf=self.confidence,
            verbose=False,
            device=self.device,
        )

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls.item())
                label = self.model.names[cls_id]
                if label not in self.allowed_classes:
                    continue
                conf = float(box.conf.item())
                xmin, ymin, xmax, ymax = map(float, box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        xmin=xmin,
                        ymin=ymin,
                        xmax=xmax,
                        ymax=ymax,
                    )
                )
        return detections
