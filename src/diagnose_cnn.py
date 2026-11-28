
import numpy as np
import tensorflow as tf  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
# Load the original GitHub CNN model
model = tf.keras.models.load_model(
    "models/cifar10_cnn_model.h5",
    compile=False
)

# Load CIFAR-10 test data
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Preprocess images as in the GitHub notebook
x_test = x_test.astype("float32") / 255.0
y_true = y_test.reshape(-1)

# Generate predictions
outputs = model.predict(x_test, batch_size=128, verbose=0)
predicted_classes = np.argmax(outputs, axis=1)

# Calculate accuracy
accuracy = np.mean(predicted_classes == y_true) * 100

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("\nCNN Diagnostic Results")
print("----------------------")
print(f"Test accuracy: {accuracy:.2f}%")

print("\nPredicted class counts:")
for i, name in enumerate(class_names):
    print(f"{name}: {np.sum(predicted_classes == i)}")

print("\nActual class counts:")
for i, name in enumerate(class_names):
    print(f"{name}: {np.sum(y_true == i)}")

print("\nModel output range:")
print("Minimum:", np.min(outputs))
print("Maximum:", np.max(outputs))
print("Output shape:", outputs.shape)
