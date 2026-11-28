
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / np.sum(exps, axis=1, keepdims=True)


def run_evaluation(model_filename, model_label, cnn_logits=False):

    model_path = MODEL_DIR / model_filename

    print(f"\nLoading {model_label}: {model_path.name}")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Load CIFAR-10 test dataset
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    x_test = x_test.astype("float32") / 255.0
    y_true = y_test.reshape(-1)

    # Warm-up prediction
    model.predict(x_test[:16], verbose=0)

    # Measure prediction time
    start = time.perf_counter()

    raw_predictions = model.predict(
        x_test,
        batch_size=128,
        verbose=0
    )

    elapsed = time.perf_counter() - start

    # CNN models return logits; DenseNet returns probabilities
    probabilities = (
        softmax(raw_predictions)
        if cnn_logits
        else raw_predictions
    )

    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / f"{model_label.lower()}_classification_report.csv"
    )

    # Confusion matrix
    pd.DataFrame(
        confusion_matrix(y_true, y_pred),
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        RESULTS_DIR / f"{model_label.lower()}_confusion_matrix.csv"
    )

    result = {
        "model": model_label,
        "test_accuracy_percent": round(float(accuracy) * 100, 2),
        "total_prediction_seconds": round(float(elapsed), 4),
        "average_ms_per_image": round(
            float(elapsed / len(x_test) * 1000), 4
        ),
        "test_images": int(len(x_test)),
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape)
    }

    print(json.dumps(result, indent=2))

    return result


def main():

    # 1. Original GitHub CNN
    original_cnn = run_evaluation(
        "cifar10_cnn_model.h5",
        "CNN_original",
        cnn_logits=True
    )

    # 2. Newly retrained CNN using original GitHub architecture
    retrained_cnn = run_evaluation(
        "cifar10_cnn_retrained.h5",
        "CNN_retrained",
        cnn_logits=True
    )

    # 3. Original GitHub DenseNet121
    original_densenet = run_evaluation(
        "DenseNet_epoch20_model.h5",
        "DenseNet121_original",
        cnn_logits=False
    )
        # 4. Improved CNN
    improved_cnn = run_evaluation(
        "cifar10_cnn_improved.keras",
        "CNN_improved",
        cnn_logits=True
    )

    # Save combined comparison
    summary = pd.DataFrame([
        original_cnn,
        retrained_cnn,
        original_densenet,
        improved_cnn
    ])

    #summary = pd.DataFrame([
    #original_cnn,
    #retrained_cnn,
    #original_densenet
    #])

    summary.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\n========== FINAL MODEL COMPARISON ==========")
    print(
        summary[
            [
                "model",
                "test_accuracy_percent",
                "total_prediction_seconds",
                "average_ms_per_image"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
