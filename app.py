import argparse
import os
from pathlib import Path

import cv2
import numpy as np

# Teachable Machine H5 exports are often legacy-Keras format.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf


def parse_labels(labels_path: Path) -> list[str]:
    labels: list[str] = []
    for raw_line in labels_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            labels.append(parts[1].strip())
        else:
            labels.append(line)
    return labels


def load_teachable_model(model_path: Path):
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except TypeError as exc:
        message = str(exc)
        if "DepthwiseConv2D" not in message or "groups" not in message:
            raise

        class DepthwiseConv2DCompat(tf.keras.layers.DepthwiseConv2D):
            @classmethod
            def from_config(cls, config):
                config = dict(config)
                config.pop("groups", None)
                return super().from_config(config)

        print("Applying DepthwiseConv2D compatibility loader for this model...")
        return tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat},
        )


def default_labels_for_model(model) -> list[str]:
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    if not isinstance(output_shape, tuple) or not output_shape or output_shape[-1] is None:
        return []

    class_count = int(output_shape[-1])
    if class_count <= 0:
        return []
    return [f"Class {i}" for i in range(class_count)]


def preprocess(frame_bgr: np.ndarray, input_shape: tuple[int, int, int, int]) -> np.ndarray:
    _, h, w, _ = input_shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    normalized = (resized.astype(np.float32) / 127.5) - 1.0
    return np.expand_dims(normalized, axis=0)


def predict_class(
    model,
    frame_bgr: np.ndarray,
    labels: list[str],
    confidence_threshold: float,
) -> tuple[str, float]:
    input_data = preprocess(frame_bgr, model.input_shape)
    predictions = model.predict(input_data, verbose=0)[0]

    best_index = int(np.argmax(predictions))
    confidence = float(predictions[best_index])

    if best_index < len(labels):
        label = labels[best_index]
    else:
        label = f"Class {best_index}"

    if confidence < confidence_threshold:
        return "Uncertain", confidence
    return label, confidence


def open_webcam_capture(preferred_index: int) -> tuple[cv2.VideoCapture, int, str]:
    backend_candidates: list[tuple[str, int]] = [("CAP_ANY", cv2.CAP_ANY)]
    if hasattr(cv2, "CAP_DSHOW"):
        backend_candidates.append(("CAP_DSHOW", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backend_candidates.append(("CAP_MSMF", cv2.CAP_MSMF))

    candidate_indexes: list[int] = []
    if preferred_index >= 0:
        candidate_indexes.append(preferred_index)
    for idx in range(5):
        if idx not in candidate_indexes:
            candidate_indexes.append(idx)

    attempted: list[str] = []
    for idx in candidate_indexes:
        for backend_name, backend in backend_candidates:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                return cap, idx, backend_name
            cap.release()
            attempted.append(f"index={idx}, backend={backend_name}")

    attempts_preview = ", ".join(attempted[:8])
    if len(attempted) > 8:
        attempts_preview += ", ..."

    raise RuntimeError(
        "Unable to open a webcam. "
        f"Tried: {attempts_preview}. "
        "Check Windows camera privacy permissions, close other apps using the camera, "
        "or run with --camera N (for example: --camera 1)."
    )


def run_webcam(model, labels: list[str], camera_index: int, confidence_threshold: float) -> None:
    cap, selected_index, selected_backend = open_webcam_capture(camera_index)

    print(
        f"Webcam started on index {selected_index} using {selected_backend}. "
        "Press 'q' to quit."
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read frame from webcam.")
            break

        label, confidence = predict_class(model, frame, labels, confidence_threshold)
        text = f"{label} ({confidence * 100:.1f}%)"

        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Teachable Machine Classifier", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_single_image(
    model,
    labels: list[str],
    image_path: Path,
    confidence_threshold: float,
) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    label, confidence = predict_class(model, frame, labels, confidence_threshold)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify images with a Teachable Machine Keras model.")
    parser.add_argument("--model", default="keras_model.h5", help="Path to keras_model.h5")
    parser.add_argument("--labels", default="labels.txt", help="Path to labels.txt")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold between 0 and 1 for displaying class labels",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional path to a single image file. If set, webcam is not used.",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    labels_path = Path(args.labels)

    if not model_path.exists():
        # Friendly fallback when users keep files in a `model/` subfolder.
        if args.model == "keras_model.h5" and Path("model/keras_model.h5").exists():
            model_path = Path("model/keras_model.h5")
        else:
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Export your model from Teachable Machine and place it here."
            )

    model = load_teachable_model(model_path)

    if not labels_path.exists() and args.labels == "labels.txt" and Path("model/labels.txt").exists():
        labels_path = Path("model/labels.txt")

    if labels_path.exists():
        labels = parse_labels(labels_path)
    else:
        labels = default_labels_for_model(model)
        if not labels:
            raise FileNotFoundError(
                f"Labels file not found: {labels_path}. Please provide labels.txt for this model."
            )
        print(
            f"Labels file not found at {labels_path}. Using generated labels: "
            f"Class 0 ... Class {len(labels) - 1}"
        )

    if args.image:
        run_single_image(model, labels, Path(args.image), args.threshold)
    else:
        run_webcam(model, labels, args.camera, args.threshold)


if __name__ == "__main__":
    main()
