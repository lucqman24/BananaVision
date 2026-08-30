"""
BananaVision — Training Model Klasifikasi Tingkat Kematangan Buah Pisang
Arsitektur : ResNet50V2 (Transfer Learning dari ImageNet)
Framework  : TensorFlow / Keras

Struktur dataset yang diharapkan (folder per kelas):

    dataset/
    ├── train/
    │   ├── unripe/    (gambar .jpg/.png)
    │   ├── ripe/
    │   ├── overripe/
    │   └── rotten/
    ├── valid/  (opsional — jika tidak ada, dibagi otomatis dari train)
    └── test/   (opsional)

Cara menjalankan:
    python train.py --data_dir dataset --epochs 15 --fine_tune_epochs 10

Output:
    ├── banana_model.keras      → model final (dipakai app.py)
    ├── class_names.json        → urutan kelas (dibaca otomatis oleh app.py)
    └── training_results/
        ├── training_curves.png
        ├── confusion_matrix.png
        └── classification_report.txt
"""

import argparse
import json
import os

import numpy as np

# ── Argumen ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Training ResNet50V2 klasifikasi kematangan pisang")
parser.add_argument("--data_dir", default="dataset", help="Folder dataset")
parser.add_argument("--epochs", type=int, default=15, help="Epoch tahap 1 (feature extraction)")
parser.add_argument("--fine_tune_epochs", type=int, default=10, help="Epoch tahap 2 (fine-tuning)")
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--img_size", type=int, default=224)
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate tahap 1")
parser.add_argument("--fine_tune_lr", type=float, default=1e-5, help="Learning rate tahap 2")
parser.add_argument("--fine_tune_at", type=int, default=150, help="Layer ke-N ke atas yang di-unfreeze")
args = parser.parse_args()

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50V2

IMG_SIZE = (args.img_size, args.img_size)
SEED = 42
OUT_DIR = "training_results"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"TensorFlow {tf.__version__} | GPU: {tf.config.list_physical_devices('GPU') or 'tidak terdeteksi (memakai CPU)'}")

# ── 1. Muat dataset ──────────────────────────────────────────────────────────
def find_split(name):
    """Cari folder split dengan beberapa kemungkinan nama."""
    for cand in (name, name.capitalize(), {"valid": "val"}.get(name, name)):
        p = os.path.join(args.data_dir, cand)
        if os.path.isdir(p):
            return p
    return None

train_dir = find_split("train")
valid_dir = find_split("valid") or find_split("validation")
test_dir  = find_split("test")

common = dict(image_size=IMG_SIZE, batch_size=args.batch_size, label_mode="categorical", seed=SEED)

if train_dir:
    if valid_dir:
        train_ds = tf.keras.utils.image_dataset_from_directory(train_dir, shuffle=True, **common)
        val_ds   = tf.keras.utils.image_dataset_from_directory(valid_dir, shuffle=False, **common)
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=0.2, subset="training", shuffle=True, **common)
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=0.2, subset="validation", shuffle=False, **common)
else:
    # Dataset tanpa split — folder kelas langsung di data_dir
    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir, validation_split=0.2, subset="training", shuffle=True, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir, validation_split=0.2, subset="validation", shuffle=False, **common)

test_ds = (tf.keras.utils.image_dataset_from_directory(test_dir, shuffle=False, **common)
           if test_dir else None)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"\nKelas terdeteksi ({num_classes}): {class_names}")

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
if test_ds:
    test_ds = test_ds.prefetch(AUTOTUNE)

# ── 2. Bangun model ──────────────────────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.10),
], name="augmentation")

base_model = ResNet50V2(include_top=False, weights="imagenet",
                        input_shape=(*IMG_SIZE, 3))
base_model.trainable = False   # Tahap 1: bekukan seluruh backbone

inputs = layers.Input(shape=(*IMG_SIZE, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.resnet_v2.preprocess_input(x)   # skala [-1, 1]
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = models.Model(inputs, outputs, name="BananaVision_ResNet50V2")

model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
              loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                     restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                         patience=2, min_lr=1e-7, verbose=1),
    tf.keras.callbacks.ModelCheckpoint("banana_model.keras", monitor="val_accuracy",
                                       save_best_only=True, verbose=1),
]

# ── 3. Tahap 1: Feature Extraction ───────────────────────────────────────────
print("\n══ TAHAP 1: Feature Extraction (backbone dibekukan) ══")
hist1 = model.fit(train_ds, validation_data=val_ds,
                  epochs=args.epochs, callbacks=callbacks)

# ── 4. Tahap 2: Fine-Tuning ──────────────────────────────────────────────────
print(f"\n══ TAHAP 2: Fine-Tuning (unfreeze layer {args.fine_tune_at}+ dari "
      f"{len(base_model.layers)} layer) ══")
base_model.trainable = True
for layer in base_model.layers[:args.fine_tune_at]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(args.fine_tune_lr),
              loss="categorical_crossentropy", metrics=["accuracy"])

total_epochs = args.epochs + args.fine_tune_epochs
hist2 = model.fit(train_ds, validation_data=val_ds,
                  initial_epoch=hist1.epoch[-1] + 1, epochs=total_epochs,
                  callbacks=callbacks)

# ── 5. Evaluasi ──────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

acc  = hist1.history["accuracy"] + hist2.history["accuracy"]
vacc = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
loss = hist1.history["loss"] + hist2.history["loss"]
vloss = hist1.history["val_loss"] + hist2.history["val_loss"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(acc, label="Train"); axes[0].plot(vacc, label="Validation")
axes[0].axvline(len(hist1.history["accuracy"]) - 1, ls="--", c="gray", label="Mulai fine-tuning")
axes[0].set_title("Akurasi"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(loss, label="Train"); axes[1].plot(vloss, label="Validation")
axes[1].axvline(len(hist1.history["loss"]) - 1, ls="--", c="gray")
axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/training_curves.png", dpi=150); plt.close()

eval_ds = test_ds if test_ds else val_ds
eval_name = "test" if test_ds else "validation"
print(f"\n══ EVALUASI (pada data {eval_name}) ══")

y_true, y_pred = [], []
for images, labels in eval_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))
y_true, y_pred = np.array(y_true), np.array(y_pred)

from sklearn.metrics import classification_report, confusion_matrix

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print(report)
with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
    f.write(f"Evaluasi pada data {eval_name}\n\n{report}")

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm, cmap="Greens")
ax.set_xticks(range(num_classes), class_names, rotation=30)
ax.set_yticks(range(num_classes), class_names)
ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150); plt.close()

test_acc = (y_true == y_pred).mean() * 100
print(f"\n✅ Selesai! Akurasi {eval_name}: {test_acc:.2f}%")
print("   • Model        : banana_model.keras")
print("   • Urutan kelas : class_names.json")
print(f"   • Grafik & laporan : {OUT_DIR}/")
print("\nJalankan webnya: python app.py")
