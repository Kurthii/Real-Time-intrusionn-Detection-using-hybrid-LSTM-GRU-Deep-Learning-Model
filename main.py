import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# -----------------------------
# Config (keep RAM usage sane)
# -----------------------------
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"      # fast but RAM-safe ops
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)

DATA_PATH = r"C:\Users\kurju\Downloads\DataSets\merged_dataset.csv"
MODEL_PATH = r"C:\Users\kurju\Python\ISD_LSTM\best_ids_model.keras"
SCALER_PATH = "scaler.pkl"
LE_PATH = "label_encoder.pkl"

LOAD_EXISTING_MODEL = True   # set False to force retrain

# -----------------------------
# 1) Load + inspect
# -----------------------------
print("🔄 Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"✅ Dataset loaded. Shape: {df.shape}")

# Detect label column automatically (common names)
cands = {"label", "Label", "class", "Class", "attack_cat", "Attack", "target"}
target_column = next((c for c in df.columns if c in cands), None)
if target_column is None:
    raise ValueError("❌ Could not find a label column. Rename it to one of: " + ", ".join(cands))
print(f"🎯 Using target column: {target_column}")

# -----------------------------
# 2) Clean + encode
# -----------------------------
df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

le = LabelEncoder()
df[target_column] = le.fit_transform(df[target_column].astype(str))
classes = le.classes_
num_classes = len(classes)
print(f"✅ Classes ({num_classes}): {list(classes)}")

# -----------------------------
# 3) Split & scale
# -----------------------------
X = df.drop(columns=[target_column]).values
y = df[target_column].values
del df  # free RAM early

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"📊 Train: {X_train.shape}, Test: {X_test.shape}")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# reshape to [samples, timesteps=1, features]
X_train = np.expand_dims(X_train, axis=1)
X_test  = np.expand_dims(X_test, axis=1)

# -----------------------------
# 4) Class weights (RAM-free balance)
# -----------------------------
cw = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = {i: float(w) for i, w in enumerate(cw)}
print("⚖️ Class weights (truncated view):", dict(list(class_weights.items())[:8]), "...")

# -----------------------------
# 5) Build or load model
# -----------------------------
if LOAD_EXISTING_MODEL and os.path.exists(MODEL_PATH):
    print("📂 Loading existing model:", MODEL_PATH)
    model = load_model(MODEL_PATH)
    history = None  # no new history when loading
else:
    model = Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(128, return_sequences=True),
        GRU(64),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    # Callbacks: Early stop + LR scheduler + best checkpoint
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", mode="max",
                        save_best_only=True, verbose=1),
    ]

    # -----------------------------
    # 6) Train (RAM-friendly)
    # -----------------------------
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,             # longer training for higher accuracy
        batch_size=512,        # safe for RAM; lower to 256 if needed
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Save final scaler & encoder
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(le, LE_PATH)
    print("💾 Saved:", MODEL_PATH, SCALER_PATH, LE_PATH)

# -----------------------------
# 7) Evaluate
# -----------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
print(f"✅ Test Accuracy: {test_acc*100:.2f}%  |  Loss: {test_loss:.4f}")

# -----------------------------
# 8) Detailed metrics
# -----------------------------
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=classes, digits=4))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=False, cmap="Blues",
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# -----------------------------
# 9) History plots (only if trained this run)
# -----------------------------
if history is not None:
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["loss"], label="Train Loss")
    plt.plot(epochs, history.history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.xlabel("Epochs"); plt.ylabel("Loss"); plt.legend()

    plt.tight_layout()
    plt.show()
