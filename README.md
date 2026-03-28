# Violence Detection with CLIP

Zero-shot violence detection in still images using OpenAI CLIP, with a lightweight Gradio interface for interactive testing and a script for dataset-level evaluation.

## Demo Preview

![Violence Detection Demo](demo.png)

## Table of Contents

1. [Project Summary](#project-summary)
2. [Key Features](#key-features)
3. [Repository Structure](#repository-structure)
4. [How It Works](#how-it-works)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Run the Web App](#run-the-web-app)
8. [Run Batch Evaluation](#run-batch-evaluation)
9. [Configuration Notes](#configuration-notes)
10. [Example Output](#example-output)
11. [Limitations](#limitations)
12. [Responsible Use](#responsible-use)
13. [Troubleshooting](#troubleshooting)
14. [Future Improvements](#future-improvements)
15. [License](#license)

## Project Summary

This project performs binary image classification:

- Class 0: Violent scene
- Class 1: Non-violent / peaceful scene

Instead of task-specific supervised training, it uses CLIP in a zero-shot setup with natural-language prompts. This makes the project simple to run and easy to adapt to new prompt formulations.

## Key Features

- Zero-shot image classification using `ViT-B/32` CLIP backbone.
- Fast interactive inference via Gradio (`app.py`).
- Scripted evaluation pipeline for folder-based test datasets (`eval.py`).
- CPU and CUDA support (automatic device selection).

## Repository Structure

```
.
|-- app.py               # Gradio interface for single-image inference
|-- model.py             # CLIP loading, text prompt encoding, prediction logic
|-- eval.py              # Dataset-level evaluation (accuracy)
|-- requirements.txt     # Python dependencies
|-- sample_images/       # Example images for quick testing
`-- README.md
```

## How It Works

1. The model loads CLIP `ViT-B/32`.
2. Two text prompts are tokenized and encoded once:
   - `"a violent scene with fighting, robbery or accident"`
   - `"a normal peaceful street with no violence"`
3. Input image is preprocessed and encoded.
4. Image-text similarity is computed and normalized with softmax.
5. The class with higher probability is returned with confidence.

## Requirements

- Python 3.9+
- `pip`
- Internet access for initial CLIP model download

Optional:

- NVIDIA GPU with CUDA for faster inference

## Installation

```bash
git clone <your-repo-url>
cd violence-detection-clip
python -m venv venv
```

### Windows (PowerShell)

```powershell
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux/macOS

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Run the Web App

Start the Gradio app:

```bash
python app.py
```

Then open the local Gradio URL shown in the terminal and upload an image.

## Run Batch Evaluation

Update the test dataset path in `eval.py`:

```python
test_path = "dataset/Test"
```

Expected folder layout:

```
dataset/
`-- Test/
    |-- Fighting/
    |-- Robbery/
    |-- RoadAccidents/
    `-- NormalVideos/
```

Run evaluation:

```bash
python eval.py
```

The script reports classification accuracy over sampled images per class.

## Configuration Notes

- In `eval.py`, each folder is sampled with `limit=100` by default in `process_folder`.
- Violence classes are mapped to label index `0`; non-violence to `1`.
- You can tune prompts in `model.py` and `eval.py` for your domain (for example, CCTV-specific language).

## Example Output

Web app prediction example:

```
a violent scene with fighting, robbery or accident (0.86)
```

Evaluation script output example:

```
Accuracy: 0.74
```

## Limitations

- Zero-shot prompts can be sensitive to wording.
- Still-image inference may miss temporal cues that video models capture.
- Accuracy depends on dataset quality, class balance, and domain match.
- Confidence scores are relative probabilities over only two prompts.

## Responsible Use

This project is intended for research and prototyping.

- Do not use as a sole basis for high-stakes or legal decisions.
- Validate performance on your target deployment environment.
- Include human review in any operational workflow.
- Assess fairness and false positive/negative impact before deployment.

## Troubleshooting

- `ModuleNotFoundError: clip`
  - Reinstall dependencies: `pip install -r requirements.txt`

- Gradio does not open automatically
  - Copy the local URL from terminal and open it in your browser.

- Very slow inference
  - Confirm GPU availability with CUDA-enabled PyTorch, or use smaller test batches.

- Evaluation returns no samples
  - Verify `test_path` and class folder names exactly match your dataset.

## Future Improvements

- Add video-level inference (frame aggregation or temporal model).
- Calibrate thresholds and add precision/recall/F1 reporting.
- Export results and confusion matrix artifacts.
- Add unit tests and CLI arguments for all runtime options.

## License

Add your preferred license (for example, MIT) in a `LICENSE` file.
