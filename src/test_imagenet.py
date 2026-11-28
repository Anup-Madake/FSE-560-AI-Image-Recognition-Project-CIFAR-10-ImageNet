
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2

print("TensorFlow version:", tf.__version__)

print("\nLoading MobileNetV2 with ImageNet weights...")

model = MobileNetV2(
    weights="imagenet",
    include_top=True,
    input_shape=(224, 224, 3)
)

print("\nModel loaded successfully!")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Number of ImageNet classes:", model.output_shape[-1])
