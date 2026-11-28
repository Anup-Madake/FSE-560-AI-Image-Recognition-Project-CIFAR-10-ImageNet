
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.utils import load_img, img_to_array

# Load pretrained ImageNet model
print("Loading MobileNetV2...")

model = MobileNetV2(
    weights="imagenet",
    include_top=True,
    input_shape=(224, 224, 3)
)

# Ask for an image path
image_path = input("Enter image path: ").strip().strip('"')

# Load and resize image
image = load_img(
    image_path,
    target_size=(224, 224)
)

image_array = img_to_array(image)

# Apply MobileNetV2 preprocessing
image_array = preprocess_input(image_array)

image_array = np.expand_dims(
    image_array,
    axis=0
)

# Predict
print("\nAnalyzing image...")

predictions = model.predict(
    image_array,
    verbose=0
)

# Display top 5 predictions
top_predictions = decode_predictions(
    predictions,
    top=5
)[0]

print("\nTop 5 ImageNet Predictions:")

for rank, (_, label, score) in enumerate(
    top_predictions,
    start=1
):
    print(
        f"{rank}. {label.replace('_', ' ').title()}: "
        f"{score * 100:.2f}%"
    )
