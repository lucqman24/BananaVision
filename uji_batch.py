"""
BananaVision — Uji Menyeluruh (Vonis Final) · Dataset Banalyzer
"""

import json
import os
import random
import re

import numpy as np
from PIL import Image

PER_CLASS = 30
random.seed(42)

print("Memuat TensorFlow…")
import tensorflow as tf
from tensorflow.keras.applications.resnet_v2 import preprocess_input

model = tf.keras.models.load_model("banana_model.keras")
class_names = json.load(open("class_names.json"))
print("Kelas:", class_names, "\n")

print("Mengunduh dataset dari Kaggle (sekali saja, selanjutnya cache)…")
import kagglehub
root = kagglehub.dataset_download("iamchaarles/banalyzer-banana-ripeness-classification-dataset")
print("Dataset di:", root, "\n")


def canon_class(name):
    s = re.sub(r"[^a-z]", "", name.lower())
    if "overripe" in s: return "overripe"
    if "unripe"   in s: return "unripe"
    if "rotten"   in s: return "rotten"
    if "ripe"     in s: return "ripe"
    return None

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

pool = {}
for dirpath, _, filenames in os.walk(root):
    imgs = [f for f in filenames if f.lower().endswith(IMG_EXT)]
    if not imgs:
        continue
    cls = canon_class(os.path.basename(dirpath))
    if cls is None or cls not in class_names:
        continue
    split = "test" if "test" in dirpath.lower() else "train"
    pool.setdefault((split, cls), []).extend(os.path.join(dirpath, f) for f in imgs)

split = "test" if all(("test", c) in pool for c in class_names) else "train"
print(f"Memakai split: {split}")

samples = []
for idx, cname in enumerate(class_names):
    files = pool.get((split, cname), [])
    assert files, f"Kelas '{cname}' tidak ditemukan — kirim output ke Claude."
    random.shuffle(files)
    samples += [(p, idx) for p in files[:PER_CLASS]]
print(f"Total citra uji: {len(samples)}\n")

raw_batch = np.stack([
    np.array(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32)
    for p, _ in samples
])
labels = np.array([y for _, y in samples])


def evaluate(batch, title):
    preds = model.predict(batch, batch_size=32, verbose=0)
    pred_idx = preds.argmax(axis=1)
    acc = (pred_idx == labels).mean() * 100
    print(f"── {title} ──")
    print(f"   AKURASI TOTAL: {acc:.2f}%")
    for i, cname in enumerate(class_names):
        mask = labels == i
        ca = (pred_idx[mask] == i).mean() * 100
        print(f"   {cname:<10} {ca:6.2f}%  ({mask.sum()} citra)")
    print()
    return acc


accA = evaluate(raw_batch, "MODE A — piksel mentah 0-255")
accB = evaluate(preprocess_input(raw_batch.copy()), "MODE B — preprocess_input [-1, 1]")

print("=" * 55)
best_mode, best_acc = (("raw", accA) if accA >= accB else ("tf", accB))
with open("preprocess_mode.txt", "w") as f:
    f.write(best_mode)

label = "A (raw)" if best_mode == "raw" else "B (tf)"
print(f"VONIS: MODE {label} menang — akurasi {best_acc:.2f}%")
print(f"Tersimpan otomatis: preprocess_mode.txt = '{best_mode}'")
print("=" * 55)

if best_acc >= 90:
    print("\n✅ Model SEHAT. Lanjutkan: python app.py")
elif best_acc >= 70:
    print("\n⚠️ Akurasi lebih rendah dari laporan Colab — kirim output ini ke Claude.")
else:
    print("\n❌ Kedua mode buruk — kirim SELURUH output ini ke Claude.")