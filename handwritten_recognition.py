"""
CodeAlpha Task 3: Handwritten Character Recognition
Dataset: MNIST (handwritten digits 0-9), downloaded automatically by Keras.
Model: Convolutional Neural Network (CNN)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import mnist

EPOCHS = 15
BATCH = 128
tf.random.set_seed(42); np.random.seed(42)

# ---------- Step 1: Load data ----------
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("Train:", x_train.shape, "Test:", x_test.shape)
print("Classes:", np.unique(y_train))

# ---------- Step 2: Preprocess ----------
x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]   # (N, 28, 28, 1)
x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]
NUM_CLASSES = 10

# ---------- Step 3: Build the CNN ----------
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    # light augmentation (only active during training)
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.08, 0.08),

    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ---------- Step 4: Train ----------
cbs = [callbacks.EarlyStopping(patience=4, restore_best_weights=True,
                               monitor="val_accuracy"),
       callbacks.ReduceLROnPlateau(factor=0.5, patience=2)]
hist = model.fit(x_train, y_train, validation_split=0.1, epochs=EPOCHS,
                 batch_size=BATCH, callbacks=cbs, verbose=2)

# ---------- Step 5: Evaluate ----------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {acc:.4f}")
pred = model.predict(x_test, verbose=0).argmax(axis=1)
print(classification_report(y_test, pred, digits=3))

# ---------- Step 6: Plots ----------
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.plot(hist.history["accuracy"], label="train")
plt.plot(hist.history["val_accuracy"], label="val"); plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2); plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="val"); plt.title("Loss"); plt.legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); plt.close()

# sample predictions (green = correct, red = wrong)
idx = np.random.choice(len(x_test), 15, replace=False)
fig, axes = plt.subplots(3, 5, figsize=(9, 6))
for ax, i in zip(axes.ravel(), idx):
    ax.imshow(x_test[i].squeeze(), cmap="gray"); ax.axis("off")
    ok = pred[i] == y_test[i]
    ax.set_title(f"True {y_test[i]} / Pred {pred[i]}", color="green" if ok else "red")
plt.tight_layout(); plt.savefig("sample_predictions.png", dpi=150); plt.close()

# most common mistakes
wrong = np.where(pred != y_test)[0][:10]
if len(wrong):
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(x_test[i].squeeze(), cmap="gray"); ax.axis("off")
        ax.set_title(f"True {y_test[i]} / Pred {pred[i]}", color="red")
    plt.tight_layout(); plt.savefig("misclassified.png", dpi=150); plt.close()

model.save("mnist_cnn.keras")
print("Saved: confusion_matrix.png, training_curves.png, sample_predictions.png, "
      "misclassified.png, mnist_cnn.keras")