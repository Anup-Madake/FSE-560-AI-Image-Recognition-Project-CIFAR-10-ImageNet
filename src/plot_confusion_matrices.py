
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "plots"
OUTPUT.mkdir(exist_ok=True)

models = {
    "Original CNN": "cnn_original_confusion_matrix.csv",
    "Retrained CNN": "cnn_retrained_confusion_matrix.csv",
    "DenseNet121": "densenet121_original_confusion_matrix.csv",
    "Improved CNN": "cnn_improved_confusion_matrix.csv"
}

for model_name, filename in models.items():

    matrix = pd.read_csv(RESULTS / filename, index_col=0)

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=matrix.columns,
        yticklabels=matrix.index
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT / f"{safe_name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

print("All confusion matrix plots saved in:", OUTPUT)
