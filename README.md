# PythonCarAI

AI to detect cars in long security footage

## Features

- Uses Ultralytics YOLO models to detect common vehicle classes (car, bus, truck, motorbike, bicycle, scooter, train).
- Streams results directly to CSV so you can analyse 40+ hours of video without exhausting memory.
- Optional annotated frame snapshots to quickly verify detections.
- Command line interface that can scan individual files or entire directories of recordings.
- Streamlit app for quick experiments on shorter clips.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# optional but recommended so that `pythoncarai` becomes available as a console script
pip install -e .
```

The first run will download the requested YOLO checkpoint (default: `yolov8n.pt`). Ensure the machine has
internet access and enough disk space for the weights.

## Usage

Process one or more videos, writing detection CSVs to `./outputs`:

```bash
python -m pythoncarai.cli \
  /path/to/footage/segment1.mp4 /path/to/footage/segment2.mp4 \
  --output-dir ./outputs
```

To scan an entire directory recursively:

```bash
python -m pythoncarai.cli /recordings --output-dir ./outputs
```

After installing the project in editable mode you can also use the console entry point:

```bash
pythoncarai /recordings --output-dir ./outputs
```

### Simple Streamlit app

Spin up a minimal web UI for quick experiments with shorter clips:

```bash
streamlit run src/pythoncarai/app.py
```

Upload a sample clip and tweak the sidebar options to adjust the model, confidence threshold, or
frame stride. The app lets you preview a subset of detections and download the generated CSV.

Key options:

- `--frame-stride 3`: only analyse every 3rd frame to speed up long recordings.
- `--annotate-every 500`: save an annotated JPEG every 500 processed frames.
- `--classes car truck bus`: restrict detection to specific class labels.
- `--model yolov8s.pt`: pick a larger model for higher accuracy.
- `--device cuda:0`: run on a specific GPU.

Each processed video produces a `<video>_detections.csv` file containing:

| video_path | frame_index | timestamp_s | label | confidence | xmin | ymin | xmax | ymax |
|------------|-------------|-------------|-------|------------|------|------|------|------|

Timestamps are seconds from the start of the clip. Bounding boxes use the original frame's pixel
coordinates.

## Developing

The source code lives under `src/pythoncarai/`. Run `python -m pythoncarai.cli --help` for all options.
