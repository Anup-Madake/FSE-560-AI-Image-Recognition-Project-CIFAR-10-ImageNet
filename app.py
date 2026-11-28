
from pathlib import Path
import io
import time

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
import base64

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# --------------------------------------------------
# CIFAR-10 MODEL INFORMATION
# --------------------------------------------------

MODEL_OPTIONS = {
    "Original CNN": {
        "file": "cifar10_cnn_model.h5",
        "logits": True
    },
    "Retrained CNN": {
        "file": "cifar10_cnn_retrained.h5",
        "logits": True
    },
    "Original DenseNet121": {
        "file": "DenseNet_epoch20_model.h5",
        "logits": False
    },
    "Improved CNN": {
        "file": "cifar10_cnn_improved.keras",
        "logits": True
    }
}

# --------------------------------------------------
# STREAMLIT SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AI Image Recognition",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ AI Image Recognition")

st.write(
    "An image classification application combining "
    "CIFAR-10 models and ImageNet pretrained MobileNetV2."
)

st.info(
    "CIFAR-10 recognizes 10 categories. ImageNet MobileNetV2 "
    "recognizes 1,000 categories. Both systems are evaluated separately."
)

# --------------------------------------------------
# LOAD CIFAR-10 MODELS
# --------------------------------------------------

@st.cache_resource
def load_model(model_filename):

    model_path = MODEL_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )

# --------------------------------------------------
# CIFAR-10 PREDICTION
# --------------------------------------------------

def predict_image(image, model_name):

    model_info = MODEL_OPTIONS[model_name]
    model = load_model(model_info["file"])

    resized_image = image.resize((32, 32))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    ) / 255.0

    batch = np.expand_dims(image_array, axis=0)

    start_time = time.perf_counter()

    output = model.predict(
        batch,
        verbose=0
    )

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000.0

    if model_info["logits"]:

        output = output - np.max(
            output,
            axis=1,
            keepdims=True
        )

        exp_output = np.exp(output)

        probabilities = exp_output / np.sum(
            exp_output,
            axis=1,
            keepdims=True
        )

    else:
        probabilities = output

    probabilities = np.asarray(
        probabilities[0],
        dtype=np.float64
    )

    return probabilities, elapsed_ms

# --------------------------------------------------
# LOAD IMAGENET MODEL
# --------------------------------------------------

@st.cache_resource
def load_imagenet_model():

    return MobileNetV2(
        weights="imagenet",
        include_top=True,
        input_shape=(224, 224, 3)
    )

# --------------------------------------------------
# IMAGENET PREDICTION
# --------------------------------------------------

def predict_imagenet(image):

    model = load_imagenet_model()

    resized_image = image.resize((224, 224))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = preprocess_input(image_array)

    batch = np.expand_dims(
        image_array,
        axis=0
    )

    start_time = time.perf_counter()

    predictions = model.predict(
        batch,
        verbose=0
    )

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000.0

    top_predictions = decode_predictions(
        predictions,
        top=5
    )[0]

    return top_predictions, elapsed_ms

# --------------------------------------------------
# EVALUATION DATA AND METRICS
# --------------------------------------------------

CONFUSION_FILES = {
    "Original CNN": "cnn_original_confusion_matrix.csv",
    "Retrained CNN": "cnn_retrained_confusion_matrix.csv",
    "Original DenseNet121": "densenet121_original_confusion_matrix.csv",
    "Improved CNN": "cnn_improved_confusion_matrix.csv",
}

# Embedded fallback data means the dashboard still works if the CSV files
# are not present. Local CSV files in results/ take priority.

EMBEDDED_MATRICES = {
    "Original CNN": [
        [232,230,1,0,17,17,341,19,48,95],
        [74,596,1,0,31,19,93,53,53,80],
        [203,256,5,0,121,39,221,79,60,16],
        [142,345,2,0,101,77,149,84,82,18],
        [302,253,1,0,108,60,105,76,74,21],
        [133,421,5,0,77,80,109,88,65,22],
        [389,191,3,0,180,37,83,77,38,2],
        [91,442,2,0,45,54,138,153,56,19],
        [130,303,0,0,10,26,215,28,110,178],
        [58,436,0,1,14,50,179,46,90,126]
    ],

    "Retrained CNN": [
        [781,14,46,23,15,4,22,15,46,34],
        [30,794,6,14,5,6,28,11,20,86],
        [83,5,553,90,58,58,83,44,12,14],
        [27,9,63,585,58,125,72,41,11,9],
        [22,1,67,89,598,51,71,89,10,2],
        [8,4,54,239,38,562,31,56,2,6],
        [4,3,36,70,34,13,824,7,3,6],
        [22,4,27,69,50,62,8,742,2,14],
        [85,23,16,26,10,7,12,6,780,35],
        [37,75,7,24,6,14,12,9,27,789]
    ],

    "Original DenseNet121": [
        [743,2,38,43,6,0,0,5,131,32],
        [46,613,2,15,1,1,0,6,127,189],
        [53,1,630,171,44,8,6,33,38,16],
        [18,4,16,805,29,43,10,32,24,19],
        [23,2,27,143,661,6,11,105,20,2],
        [19,2,25,345,24,485,3,63,20,14],
        [28,2,32,171,78,28,582,26,24,29],
        [24,0,9,68,8,8,0,853,17,13],
        [22,1,2,25,0,0,0,0,921,29],
        [28,13,1,16,1,1,0,3,34,903]
    ],

    "Improved CNN": [
        [707,13,140,23,17,0,11,3,54,32],
        [4,922,4,3,4,1,12,0,6,44],
        [34,0,754,31,54,22,96,5,3,1],
        [10,1,88,612,54,70,150,3,7,5],
        [2,1,82,32,759,3,106,12,3,0],
        [3,2,83,249,47,534,65,12,2,3],
        [2,0,29,30,10,2,923,2,1,1],
        [8,2,47,59,135,52,15,676,1,5],
        [35,15,22,13,3,1,7,0,891,13],
        [22,73,7,17,2,1,16,3,17,842]
    ],
}

MODEL_METRICS = {
    "Original CNN": {
        "accuracy": 14.93,
        "total_seconds": 0.8429,
        "avg_ms": 0.0843
    },
    "Retrained CNN": {
        "accuracy": 70.08,
        "total_seconds": 0.5688,
        "avg_ms": 0.0569
    },
    "Original DenseNet121": {
        "accuracy": 71.96,
        "total_seconds": 6.5102,
        "avg_ms": 0.6510
    },
    "Improved CNN": {
        "accuracy": 76.20,
        "total_seconds": 0.9142,
        "avg_ms": 0.0914
    },
}


def load_confusion_matrix(model_name):

    path = RESULTS_DIR / CONFUSION_FILES[model_name]

    if path.exists():

        matrix = pd.read_csv(
            path,
            index_col=0
        )

        matrix = matrix.reindex(
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        return matrix.fillna(0).astype(int)

    return pd.DataFrame(
        EMBEDDED_MATRICES[model_name],
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )


def calculate_metrics(matrix):

    values = matrix.to_numpy(dtype=np.float64)

    true_positive = np.diag(values)
    support = values.sum(axis=1)
    predicted = values.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0
    )

    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    return {
        "Precision (%)": float(precision.mean() * 100),
        "Recall (%)": float(recall.mean() * 100),
        "F1-score (%)": float(f1.mean() * 100),
        "Accuracy (%)": float(
            true_positive.sum() / values.sum() * 100
        ),
    }


def build_evaluation_table():

    rows = []

    for name in MODEL_METRICS:

        matrix = load_confusion_matrix(name)
        scores = calculate_metrics(matrix)
        base = MODEL_METRICS[name]

        rows.append({
            "Model": name,
            "Accuracy (%)": base["accuracy"],
            "Precision (%)": scores["Precision (%)"],
            "Recall (%)": scores["Recall (%)"],
            "F1-score (%)": scores["F1-score (%)"],
            "Total prediction time (s)": base["total_seconds"],
            "Average time (ms/image)": base["avg_ms"],
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# SESSION STATE: UPLOAD / PREDICTION HISTORY
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Image Classification",
        "Prediction History",
        "Error Analysis",
        "About Project"
    ],
)

# --------------------------------------------------
# PAGE 1: DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Model Evaluation Dashboard")

    st.write(
        "Evaluation results for the four CIFAR-10 models "
        "on the same 10,000-image test set."
    )

    evaluation = build_evaluation_table()

    best_accuracy = evaluation.loc[
        evaluation["Accuracy (%)"].idxmax()
    ]

    fastest = evaluation.loc[
        evaluation["Average time (ms/image)"].idxmin()
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best accuracy",
        f"{best_accuracy['Accuracy (%)']:.2f}%",
        best_accuracy["Model"]
    )

    c2.metric(
        "Fastest model",
        f"{fastest['Average time (ms/image)']:.4f} ms/image",
        fastest["Model"]
    )

    c3.metric(
        "Models evaluated",
        str(len(evaluation))
    )

    c4.metric(
        "Test images per model",
        "10,000"
    )

    st.subheader("Performance metrics")

    st.dataframe(
        evaluation.round(2),
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Accuracy comparison")

        st.bar_chart(
            evaluation.set_index("Model")[["Accuracy (%)"]]
        )

    with right:

        st.subheader("Average inference time")

        st.bar_chart(
            evaluation.set_index("Model")[
                ["Average time (ms/image)"]
            ]
        )

    st.subheader("Precision, recall and F1-score")

    metric_chart = evaluation.set_index("Model")[
        [
            "Precision (%)",
            "Recall (%)",
            "F1-score (%)"
        ]
    ]

    st.bar_chart(metric_chart)

    st.subheader("AI model recommendation")

    st.write(
        "Choose the model according to the priority "
        "of your application:"
    )

    r1, r2 = st.columns(2)

    with r1:

        st.success(
            "**For highest test accuracy: Improved CNN**\n\n"
            "76.20% accuracy and 0.0914 ms/image "
            "in this evaluation."
        )

    with r2:

        st.info(
            "**For fastest inference: Retrained CNN**\n\n"
            "0.0569 ms/image and 70.08% accuracy "
            "in this evaluation."
        )

    st.caption(
        "Recommendation is based on the supplied CIFAR-10 test results. "
        "Timing may vary across hardware and runs. Precision, recall and "
        "F1 are macro averages calculated from each confusion matrix."
    )

# --------------------------------------------------
# PAGE 2: IMAGE CLASSIFICATION
# --------------------------------------------------

elif page == "Image Classification":

    st.header("Upload and Classify an Image")

    st.write(
        "Compare your image using the four CIFAR-10 models, "
        "or classify it separately with ImageNet MobileNetV2."
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="combined_upload"
    )

    if uploaded_file is not None:

       
        image_bytes = uploaded_file.getvalue()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Convert uploaded image to JPEG in memory
        image_buffer = io.BytesIO()
        image.save(image_buffer, format="JPEG")

        # Encode image as Base64
        encoded_image = base64.b64encode(
            image_buffer.getvalue()
        ).decode("utf-8")

        # Display image directly in the browser
        st.markdown(
            f"""
            <div style="display:flex; justify-content:center; margin:20px 0;">
                <img
                    src="data:image/jpeg;base64,{encoded_image}"
                    alt="Uploaded image preview"
                    style="max-width:300px; max-height:300px;
                           object-fit:contain; border-radius:10px;"
                />
            </div>
            """,
            unsafe_allow_html=True
        )


        if st.button(
            "Compare CIFAR-10 Models",
            type="primary"
        ):

            all_results = []

            try:

                progress = st.progress(0)

                with st.spinner(
                    "Testing all four CIFAR-10 models..."
                ):

                    for position, model_name in enumerate(
                        MODEL_OPTIONS
                    ):

                        probabilities, elapsed_ms = predict_image(
                            image,
                            model_name
                        )

                        best_index = int(
                            np.argmax(probabilities)
                        )

                        top_indices = np.argsort(
                            probabilities
                        )[::-1][:3]

                        all_results.append({
                            "Model": model_name,
                            "Prediction": CLASS_NAMES[
                                best_index
                            ].title(),
                            "Confidence (%)": round(
                                float(probabilities[best_index]) * 100,
                                2
                            ),
                            "Inference Time (ms)": round(
                                elapsed_ms,
                                2
                            ),
                            "Probabilities": probabilities,
                            "Top Indices": top_indices,
                        })

                        progress.progress(
                            (position + 1) / len(MODEL_OPTIONS)
                        )

                st.success(
                    "All four CIFAR-10 models completed successfully."
                )

                summary = pd.DataFrame([
                    {
                        k: v
                        for k, v in item.items()
                        if k in [
                            "Model",
                            "Prediction",
                            "Confidence (%)",
                            "Inference Time (ms)"
                        ]
                    }
                    for item in all_results
                ])

                st.subheader("Prediction comparison")

                st.dataframe(
                    summary,
                    use_container_width=True,
                    hide_index=True
                )

                best_result = max(
                    all_results,
                    key=lambda item: item["Confidence (%)"]
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Highest confidence",
                    best_result["Model"]
                )

                b.metric(
                    "Predicted class",
                    best_result["Prediction"]
                )

                c.metric(
                    "Confidence",
                    f"{best_result['Confidence (%)']:.2f}%"
                )

                st.caption(
                    "The highest confidence score does not prove "
                    "that a prediction is correct."
                )

                st.subheader("Top 3 predictions from each model")

                for result in all_results:

                    with st.expander(result["Model"]):

                        for index in result["Top Indices"]:

                            class_name = CLASS_NAMES[
                                int(index)
                            ].title()

                            score = float(
                                result["Probabilities"][index]
                            ) * 100

                            st.write(
                                f"**{class_name}** — {score:.2f}%"
                            )

                            st.progress(
                                min(max(score / 100, 0.0), 1.0)
                            )

                st.session_state.prediction_history.insert(0, {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": uploaded_file.name,
                    "image_bytes": image_bytes,
                    "system": "CIFAR-10 (4 models)",
                    "results": summary.to_dict(orient="records"),
                })

            except Exception as error:

                st.error("CIFAR-10 comparison failed.")
                st.exception(error)

        st.divider()

        st.subheader("ImageNet classification")

        st.write(
            "MobileNetV2 is pretrained on ImageNet and predicts "
            "among 1,000 ImageNet categories. This is a separate "
            "model and is not part of the CIFAR-10 benchmark."
        )

        if st.button("Classify with ImageNet"):

            try:

                with st.spinner(
                    "Loading MobileNetV2 and analyzing image..."
                ):

                    predictions, elapsed_ms = predict_imagenet(
                        image
                    )

                top = predictions[0]

                a, b = st.columns(2)

                a.metric(
                    "Predicted class",
                    top[1].replace("_", " ").title()
                )

                b.metric(
                    "Inference time",
                    f"{elapsed_ms:.2f} ms"
                )

                rows = []

                for rank, prediction in enumerate(
                    predictions,
                    start=1
                ):

                    _, class_name, score = prediction

                    confidence = float(score) * 100

                    rows.append({
                        "Rank": rank,
                        "Class": class_name.replace(
                            "_", " "
                        ).title(),
                        "Confidence (%)": round(
                            confidence,
                            2
                        )
                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True
                )

                st.session_state.prediction_history.insert(0, {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": uploaded_file.name,
                    "image_bytes": image_bytes,
                    "system": "ImageNet MobileNetV2",
                    "results": rows,
                })

            except Exception as error:

                st.error("ImageNet classification failed.")
                st.exception(error)


# --------------------------------------------------
# PAGE 3: PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    st.header("Prediction History")

    st.write(
        "Predictions made during this Streamlit session "
        "are listed here. History is kept in session memory "
        "and resets when the session ends."
    )

    history = st.session_state.prediction_history

    if not history:

        st.info(
            "No predictions yet. Open Image Classification "
            "and test an image first."
        )

    else:

        if st.button("Clear prediction history"):

            st.session_state.prediction_history = []
            st.rerun()

        for index, item in enumerate(history):

            with st.expander(
                f"{item['filename']} — {item['system']} — {item['time']}",
                expanded=(index == 0)
            ):

                st.image(
                    item["image_bytes"],
                    width=180
                )

                st.dataframe(
                    pd.DataFrame(item["results"]),
                    use_container_width=True,
                    hide_index=True
                )

# --------------------------------------------------
# PAGE 4: ERROR ANALYSIS
# --------------------------------------------------

elif page == "Error Analysis":

    st.header("Error Analysis")

    st.write(
        "Explore which CIFAR-10 classes each model predicts "
        "correctly and where it makes mistakes."
    )

    selected_model = st.selectbox(
        "Select a model",
        list(CONFUSION_FILES.keys())
    )

    matrix = load_confusion_matrix(selected_model)

    metrics = calculate_metrics(matrix)

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{metrics['Accuracy (%)']:.2f}%"
    )

    b.metric(
        "Macro precision",
        f"{metrics['Precision (%)']:.2f}%"
    )

    c.metric(
        "Macro recall",
        f"{metrics['Recall (%)']:.2f}%"
    )

    d.metric(
        "Macro F1-score",
        f"{metrics['F1-score (%)']:.2f}%"
    )

    st.subheader("Confusion matrix")

    st.caption(
        "Rows are actual classes; columns are predicted classes. "
        "The diagonal contains correct predictions."
    )

    # Display confusion matrix directly as a table
    st.dataframe(
        matrix,
        use_container_width=True
    )

    errors = matrix.copy()

    np.fill_diagonal(
        errors.values,
        0
    )

    error_pairs = []

    for actual in CLASS_NAMES:

        for predicted in CLASS_NAMES:

            count = int(
                errors.loc[actual, predicted]
            )

            if count > 0:

                error_pairs.append({
                    "Actual class": actual.title(),
                    "Predicted class": predicted.title(),
                    "Misclassified images": count
                })

    top_errors = (
        pd.DataFrame(error_pairs)
        .sort_values(
            "Misclassified images",
            ascending=False
        )
        .head(10)
    )

    st.subheader("Most frequent classification errors")

    st.dataframe(
        top_errors,
        use_container_width=True,
        hide_index=True
    )

    # Display each actual-to-predicted error pair separately
    chart_data = top_errors.copy()

    chart_data["Error pair"] = (
        chart_data["Actual class"]
        + " → "
        + chart_data["Predicted class"]
    )

    st.bar_chart(
        chart_data.set_index("Error pair")[
            ["Misclassified images"]
        ]
    )

    per_class = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Correct predictions": np.diag(
            matrix.to_numpy()
        ),
        "Total actual images": matrix.sum(
            axis=1
        ).to_numpy(),
        "Recall (%)": (
            np.diag(matrix.to_numpy())
            / matrix.sum(axis=1).to_numpy()
            * 100
        ),
    })

    st.subheader("Class-wise recall")

    st.dataframe(
        per_class.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        per_class.set_index("Class")[["Recall (%)"]]
    )

    st.caption(
        "These files contain aggregate confusion counts, not "
        "the original test images. Therefore, this page can "
        "show error counts and class pairs but cannot display "
        "the actual misclassified test-image examples."
    )

# --------------------------------------------------
# PAGE 5: ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.header("About This Project")

    st.write(
        "This project explores image classification using "
        "four CIFAR-10 models and a separate pretrained "
        "ImageNet MobileNetV2 model."
    )

    st.subheader("CIFAR-10 dataset")

    st.write(
        "- 50,000 training images\n"
        "- 10,000 test images\n"
        "- Image dimensions: 32 × 32 pixels\n"
        "- 10 image categories"
    )

    st.subheader("ImageNet model")

    st.write(
        "MobileNetV2 is pretrained on ImageNet and predicts "
        "among 1,000 categories using 224 × 224 input images."
    )

    st.subheader("Models evaluated")

    for name in MODEL_OPTIONS:
        st.write(f"- {name}")

    st.subheader("Application features")

    st.write(
        "- Evaluation dashboard with accuracy, precision, "
        "recall, F1-score and inference time\n"
        "- Image upload and model predictions\n"
        "- Session-based prediction history\n"
        "- Confusion matrix and classification error analysis\n"
        "- Accuracy-versus-speed model recommendations"
    )

st.divider()

st.caption(
    "FSE 560 | AI Image Recognition Project | CIFAR-10 + ImageNet"
)
