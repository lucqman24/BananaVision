"""
BananaVision — Diagnosa Mode Preprocessing
==========================================
Menguji DUA cara memberi input ke model, lalu menyimpan mode yang benar
agar dipakai otomatis oleh app.py.

Cara pakai:
    python diagnosa.py "C:\\path\\ke\\foto_pisang_hijau.jpg"

Gunakan foto pisang yang KAMU TAHU kondisinya (mis. pisang hijau = unripe).
"""

import json
import os
import sys

import numpy as np
from PIL import Image

print("Memuat TensorFlow…")
import tensorflow as tf
from tensorflow.keras.applications.resnet_v2 import preprocess_input

print(f"TensorFlow {tf.__version__}\n")

# ── Muat model & kelas ──
assert os.path.exists("banana_model.keras"), "banana_model.keras tidak ditemukan di folder ini"
model = tf.keras.models.load_model("banana_model.keras")
class_names = json.load(open("class_names.json"))
print("Urutan kelas :", class_names)

n_out = model.output_shape[-1]
assert n_out == len(class_names), f"Output model ({n_out}) != jumlah kelas ({len(class_names)})!"

print("Layer model  :", [l.__class__.__name__ for l in model.layers], "\n")

# ── Muat gambar uji ──
if len(sys.argv) > 1:
    img_path = sys.argv[1]
else:
    img_path = input("Masukkan path foto pisang (seret file ke jendela ini lalu Enter): ").strip().strip('"')

img = Image.open(img_path).convert("RGB").resize((224, 224))
arr = np.array(img, dtype=np.float32)
print(f"Gambar uji   : {img_path}\n")

# ── Uji kedua mode ──
def show(preds, title):
    preds = np.asarray(preds).reshape(-1)
    order = np.argsort(preds)[::-1]
    print(f"── {title} ──")
    for i in order:
        bar = "█" * int(preds[i] * 30)
        print(f"   {class_names[i]:<10} {preds[i]*100:6.2f}%  {bar}")
    print()
    return class_names[int(order[0])], float(preds[order[0]])

pA = model.predict(np.expand_dims(arr, 0), verbose=0)
topA, confA = show(pA, "MODE A — piksel mentah 0-255")

pB = model.predict(np.expand_dims(preprocess_input(arr.copy()), 0), verbose=0)
topB, confB = show(pB, "MODE B — preprocess_input [-1, 1]")

# ── Verdict ──
print("=" * 55)
print(f"MODE A menebak : {topA}  ({confA*100:.2f}%)")
print(f"MODE B menebak : {topB}  ({confB*100:.2f}%)")
print("=" * 55)
print("\nMana yang SESUAI dengan kondisi pisang di foto?")
print("(contoh: foto pisang hijau → jawaban benar = unripe)\n")

choice = ""
while choice not in ("A", "B"):
    choice = input("Ketik A atau B lalu Enter: ").strip().upper()

mode = "raw" if choice == "A" else "tf"
with open("preprocess_mode.txt", "w") as f:
    f.write(mode)

print(f"\n✅ Tersimpan: preprocess_mode.txt = '{mode}'")
print("app.py akan otomatis memakai mode ini.")
print("Sekarang jalankan:  python app.py")
