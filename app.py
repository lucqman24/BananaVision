"""
BananaVision — Sistem Klasifikasi Tingkat Kematangan Buah Pisang
Backend Flask + TensorFlow (ResNet50V2)

Cara menjalankan:
    python train.py   (sekali, untuk melatih model)
    python app.py
Lalu buka http://127.0.0.1:5000
"""

import io
import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

# ── Konfigurasi ──────────────────────────────────────────────────────────────
# Model dihasilkan oleh train.py; bisa juga folder SavedModel atau file .h5
MODEL_PATH = os.environ.get("MODEL_PATH", "banana_model.keras")

IMG_SIZE = (224, 224)          # Input ResNet50V2
MAX_FILE_MB = 16               # Batas ukuran unggahan
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}

# Urutan kelas dibaca otomatis dari class_names.json (dibuat oleh train.py).
# Jika file tidak ada, gunakan urutan default alfabetis di bawah.
DEFAULT_CLASS_NAMES = ["overripe", "ripe", "rotten", "unripe"]
if os.path.exists("class_names.json"):
    with open("class_names.json") as f:
        CLASS_NAMES = json.load(f)
    print(f"[BananaVision] Urutan kelas dari class_names.json: {CLASS_NAMES}")
else:
    CLASS_NAMES = DEFAULT_CLASS_NAMES

# ── Validasi "bukan pisang" (gate) ──────────────────────────────────────────
# Sebelum masuk model kematangan, gambar dicek dulu oleh MobileNetV2
# (pretrained ImageNet) — apakah objeknya memang pisang?
GATE_ENABLED = True
GATE_TOP_K = 5           # cek 'banana' di 5 prediksi teratas ImageNet
GATE_MIN_PROB = 0.08     # probabilitas 'banana' minimal 8%
# Ambang keyakinan model kematangan; di bawah ini hasil diberi catatan
LOW_CONFIDENCE = 60.0

# Informasi tiap kelas — dikirim ke frontend agar hasil mudah dipahami
CLASS_INFO = {
  "id": {
    "unripe": {
        "label": "Mentah (Unripe)", "emoji": "🟢", "color": "#52B788",
        "description": "Kulit buah didominasi warna hijau dengan tekstur keras. Kadar pati masih tinggi sehingga rasa cenderung sepat dan belum manis.",
        "recommendation": "Diamkan 2–4 hari pada suhu ruang hingga mencapai fase matang sebelum dikonsumsi.",
        "storage": "Simpan pada suhu ruang, terhindar dari sinar matahari langsung. Pematangan dapat dipercepat dengan menyimpannya bersama apel dalam wadah tertutup.",
    },
    "ripe": {
        "label": "Matang (Ripe)", "emoji": "🟡", "color": "#F2B705",
        "description": "Kulit berwarna kuning cerah merata — fase konsumsi optimal dengan kandungan gula tertinggi dan tekstur ideal.",
        "recommendation": "Kondisi terbaik untuk konsumsi langsung maupun penyajian segar.",
        "storage": "Konsumsi dalam 1–2 hari, atau simpan di kulkas untuk memperlambat pematangan (kulit menggelap namun daging buah tetap baik).",
    },
    "overripe": {
        "label": "Terlalu Matang (Overripe)", "emoji": "🟤", "color": "#B08154",
        "description": "Bintik cokelat meluas pada kulit dan tekstur daging buah melunak akibat degradasi pati menjadi gula.",
        "recommendation": "Masih layak konsumsi — sangat sesuai untuk banana bread, smoothie, atau pisang goreng.",
        "storage": "Segera diolah, atau kupas dan bekukan untuk pemanfaatan berikutnya.",
    },
    "rotten": {
        "label": "Busuk (Rotten)", "emoji": "⚫", "color": "#4A3B33",
        "description": "Perubahan warna gelap meluas disertai indikasi pembusukan: aroma fermentasi, tekstur berair, atau pertumbuhan jamur.",
        "recommendation": "Tidak layak konsumsi. Disarankan dibuang atau dimanfaatkan sebagai kompos.",
        "storage": "Segera pisahkan dari buah lain untuk mencegah penyebaran pembusukan.",
    },
  },
  "en": {
    "unripe": {
        "label": "Unripe", "emoji": "🟢", "color": "#52B788",
        "description": "The peel is predominantly green with a firm texture. Starch content is still high, so the taste is astringent rather than sweet.",
        "recommendation": "Leave at room temperature for 2–4 days until it reaches the ripe stage before eating.",
        "storage": "Store at room temperature away from direct sunlight. Ripening can be accelerated by placing it with an apple in a closed container.",
    },
    "ripe": {
        "label": "Ripe", "emoji": "🟡", "color": "#F2B705",
        "description": "Evenly bright-yellow peel — the optimal consumption stage with the highest sugar content and ideal texture.",
        "recommendation": "Best condition for direct consumption or fresh serving.",
        "storage": "Consume within 1–2 days, or refrigerate to slow ripening (the peel darkens but the flesh stays good).",
    },
    "overripe": {
        "label": "Overripe", "emoji": "🟤", "color": "#B08154",
        "description": "Brown spots spread across the peel and the flesh softens as starch degrades into sugar.",
        "recommendation": "Still edible — perfect for banana bread, smoothies, or fried banana.",
        "storage": "Process soon, or peel and freeze for later use.",
    },
    "rotten": {
        "label": "Rotten", "emoji": "⚫", "color": "#4A3B33",
        "description": "Extensive dark discoloration with signs of decay: fermented smell, watery texture, or mold growth.",
        "recommendation": "Not fit for consumption. Discard or compost it.",
        "storage": "Separate it from other fruit immediately to prevent decay from spreading.",
    },
  },
}

NOT_BANANA_MSG = {
  "id": {"message": "Objek pisang tidak terdeteksi pada citra.",
         "hint": "Sistem mendeteksi objek yang lebih menyerupai '{guess}'. Silakan unggah citra satu buah pisang yang terlihat jelas, dengan latar sederhana dan pencahayaan merata."},
  "en": {"message": "No banana detected in the image.",
         "hint": "The system detected an object that looks more like '{guess}'. Please upload a clear photo of a single banana with a simple background and even lighting."},
}

LOW_CONF_MSG = {
  "id": "Tingkat konfidensi model tergolong rendah untuk citra ini, sehingga hasil berpotensi kurang akurat. Disarankan mengunggah ulang citra dengan pencahayaan lebih merata dan objek terlihat penuh.",
  "en": "The model's confidence is low for this image, so the result may be less accurate. Try re-uploading with more even lighting and the banana fully visible.",
}

# ── Inisialisasi aplikasi & model ────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024

model = None
model_error = None
gate_model = None


def load_model():
    """Muat model sekali saat server dinyalakan."""
    global model, model_error, gate_model

    # Model penjaga: mengecek apakah gambar berisi pisang
    if GATE_ENABLED:
        try:
            from tensorflow.keras.applications import MobileNetV2

            gate_model = MobileNetV2(weights="imagenet")
            print("[BananaVision] Model validasi 'bukan pisang' siap (MobileNetV2).")
        except Exception as e:
            print(f"[BananaVision] Gate tidak aktif ({e}) — validasi pisang dilewati.")

    try:
        import tensorflow as tf

        # Fallback: cari model di lokasi umum jika MODEL_PATH tidak ditemukan
        path = MODEL_PATH
        if not os.path.exists(path):
            for cand in ("banana_model.keras", "banana_model.h5", "model.h5", "banana_savedmodel"):
                if os.path.exists(cand):
                    path = cand
                    break

        if os.path.isdir(path):
            # Format SavedModel
            try:
                model = tf.keras.models.load_model(path)
            except Exception:
                # Fallback untuk SavedModel non-Keras (TF murni)
                model = tf.keras.layers.TFSMLayer(path, call_endpoint="serving_default")
        else:
            model = tf.keras.models.load_model(path)
        print(f"[BananaVision] Model berhasil dimuat dari: {path}")
    except Exception as e:
        model_error = str(e)
        print(f"[BananaVision] Gagal memuat model: {e}")
        print("[BananaVision] Server tetap berjalan — endpoint /predict akan mengembalikan pesan error.")


# Mode preprocessing ditentukan oleh hasil diagnosa.py (file preprocess_mode.txt):
#   "raw" → kirim piksel mentah 0-255 (model sudah berisi scaling di dalamnya)
#   "tf"  → terapkan preprocess_input [-1,1] di sini
PREPROCESS_MODE = "raw"
if os.path.exists("preprocess_mode.txt"):
    PREPROCESS_MODE = open("preprocess_mode.txt").read().strip() or "raw"
print(f"[BananaVision] Mode preprocessing: {PREPROCESS_MODE}")


def preprocess(image: Image.Image) -> np.ndarray:
    """Ubah gambar menjadi tensor input model sesuai PREPROCESS_MODE."""
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    if PREPROCESS_MODE == "tf":
        from tensorflow.keras.applications.resnet_v2 import preprocess_input
        arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)        # (1, 224, 224, 3)


def check_is_banana(image: Image.Image):
    """
    Cek apakah gambar berisi pisang memakai MobileNetV2 (ImageNet).
    Return: (is_banana: bool, banana_prob: float, top_guess: str)
    """
    if gate_model is None:
        return True, 1.0, ""   # gate tidak aktif → loloskan saja

    from tensorflow.keras.applications.mobilenet_v2 import (
        decode_predictions, preprocess_input as mn_preprocess)

    img = image.convert("RGB").resize((224, 224))
    arr = mn_preprocess(np.array(img, dtype=np.float32))
    preds = gate_model.predict(np.expand_dims(arr, 0), verbose=0)

    decoded = decode_predictions(preds, top=GATE_TOP_K)[0]
    banana_prob = 0.0
    for (_, name, prob) in decoded:
        if name == "banana":
            banana_prob = float(prob)
            break

    top_guess = decoded[0][1].replace("_", " ")
    is_banana = banana_prob >= GATE_MIN_PROB
    return is_banana, banana_prob, top_guess


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
    })


@app.route("/predict", methods=["POST"])
def predict():
    # Validasi model
    if model is None:
        return jsonify({
            "success": False,
            "error": "Model belum termuat di server.",
            "detail": model_error or f"Pastikan model ada di '{MODEL_PATH}' lalu restart server.",
        }), 503

    # Validasi file
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Tidak ada gambar yang dikirim."}), 400

    lang = request.form.get("lang", "id")
    if lang not in CLASS_INFO:
        lang = "id"
    INFO = CLASS_INFO[lang]

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Nama file kosong."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXT:
        return jsonify({
            "success": False,
            "error": f"Format .{ext} tidak didukung. Gunakan PNG, JPG, JPEG, atau WEBP.",
        }), 400

    try:
        image = Image.open(io.BytesIO(file.read()))
    except Exception:
        return jsonify({"success": False, "error": "File tidak bisa dibaca sebagai gambar."}), 400

    # Validasi: apakah ini benar-benar pisang?
    try:
        is_banana, banana_prob, top_guess = check_is_banana(image)
        if not is_banana:
            m = NOT_BANANA_MSG[lang]
            return jsonify({
                "success": True,
                "is_banana": False,
                "message": m["message"],
                "hint": m["hint"].format(guess=top_guess),
            })
    except Exception as e:
        print(f"[BananaVision] Gate error (dilewati): {e}")

    # Prediksi kematangan
    try:
        batch = preprocess(image)
        preds = model.predict(batch, verbose=0)

        # TFSMLayer bisa mengembalikan dict
        if isinstance(preds, dict):
            preds = list(preds.values())[0]
        preds = np.asarray(preds).reshape(-1)

        # Jika output belum berupa probabilitas, terapkan softmax
        if not np.isclose(preds.sum(), 1.0, atol=1e-3) or (preds < 0).any():
            exp = np.exp(preds - preds.max())
            preds = exp / exp.sum()

        idx = int(np.argmax(preds))
        class_key = CLASS_NAMES[idx]
        info = INFO[class_key]

        probabilities = [
            {
                "class": name,
                "label": INFO[name]["label"],
                "emoji": INFO[name]["emoji"],
                "color": INFO[name]["color"],
                "probability": round(float(preds[i]) * 100, 2),
            }
            for i, name in enumerate(CLASS_NAMES)
        ]
        probabilities.sort(key=lambda p: p["probability"], reverse=True)

        confidence = round(float(preds[idx]) * 100, 2)
        note = LOW_CONF_MSG[lang] if confidence < LOW_CONFIDENCE else None

        return jsonify({
            "success": True,
            "is_banana": True,
            "note": note,
            "prediction": {
                "class": class_key,
                "label": info["label"],
                "emoji": info["emoji"],
                "color": info["color"],
                "confidence": confidence,
                "description": info["description"],
                "recommendation": info["recommendation"],
                "storage": info["storage"],
            },
            "probabilities": probabilities,
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": "Terjadi kesalahan saat memproses gambar.",
            "detail": str(e),
        }), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify({
        "success": False,
        "error": f"Ukuran file melebihi {MAX_FILE_MB} MB. Kecilkan gambarnya lalu coba lagi.",
    }), 413


if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="127.0.0.1", port=5000)
