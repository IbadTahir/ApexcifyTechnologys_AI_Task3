# Task 3 - Image Classifier with Teachable Machine Model

This project uses a pre-trained image classification model exported from Google Teachable Machine.
It can classify live webcam frames or a single image using TensorFlow/Keras.

## Goal

Use an already-trained model (`keras_model.h5`) and labels file (`labels.txt`) to run image classification without training from scratch.

## What This Project Demonstrates

- What a model is
- How image classification works
- How to use a pre-trained Teachable Machine model in Python

Example classes in this project:
- Happy
- Neutral
- Sad

## Project Files

- `app.py` - Main classifier app (webcam mode + single-image mode)
- `keras_model.h5` - Exported Teachable Machine model
- `labels.txt` - Class names for model outputs
- `requirements.txt` - Python dependencies

## Dependencies

Direct dependencies used by this project:
- tensorflow
- tf_keras
- opencv-python
- numpy

Install from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

## Setup (Windows PowerShell)

1. Create virtual environment:

```powershell
python -m venv .venv
```

2. Activate environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

### Webcam Classification

```powershell
python app.py
```

Optional camera index:

```powershell
python app.py --camera 1
```

### Single Image Classification

```powershell
python app.py --image path_to_image.jpg
```

## Optional Arguments

- `--model` path to model file (default: `keras_model.h5`)
- `--labels` path to labels file (default: `labels.txt`)
- `--camera` webcam index (default: `0`)
- `--threshold` confidence threshold between 0 and 1 (default: `0.5`)
- `--image` run prediction on one image instead of webcam

## Notes

- The app supports both root-level files and Teachable Machine style `model/` folder fallback.
- Press `q` to quit webcam mode.

## Troubleshooting

### Camera Not Opening

If you see a camera index error:
- Check Windows Settings -> Privacy and security -> Camera
- Turn on camera access for desktop apps
- Close other apps using webcam (Zoom, Teams, browser tabs)
- Try another camera index, for example `--camera 1`

### TensorFlow Warnings

oneDNN and deprecation warnings are common and usually not fatal.
If the app starts and webcam window opens, classification is working.

## Uploading to GitHub

Recommended files to upload:
- `app.py`
- `requirements.txt`
- `README.md`
- `labels.txt`
- `keras_model.h5` (if model file size is acceptable for your repo)

Do not upload:
- `.venv/`
- `__pycache__/`

If `keras_model.h5` is too large, use Git LFS or provide a download link in this README.
