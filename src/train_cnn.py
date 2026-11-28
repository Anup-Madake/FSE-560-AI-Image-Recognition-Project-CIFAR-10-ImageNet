
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load CIFAR-10 dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Preprocessing from the original GitHub notebook
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Original GitHub CNN architecture
model = models.Sequential([
    layers.Conv2D(
        32, (3, 3), activation="relu",
        input_shape=(32, 32, 3)
    ),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),

    layers.Dense(64, activation="relu"),
    layers.Dense(10)
])

# Original GitHub training configuration
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"]
)

model.summary()

# Train the fresh model
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_test, y_test),
    batch_size=32
)

# Evaluate the model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
)

print("\nFresh CNN Results")
print("-----------------")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# Save under a new filename
save_path = MODEL_DIR / "cifar10_cnn_retrained.h5"
model.save(save_path)

print(f"\nNew model saved at: {save_path}")
