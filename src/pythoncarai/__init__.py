"""PythonCarAI package.

Tools for running vehicle detection pipelines over long-form video archives.
"""

from .detection import Detection, VehicleDetector
from .video_processing import process_video

__all__ = [
    "Detection",
    "VehicleDetector",
    "process_video",
]
