# 🍌 BananaVision

**A Banana Ripeness Classifier — AI Ripeness Classification**

A deep learning project that classifies bananas into four ripeness categories — **Unripe**, **Ripe**, **Overripe**, and **Rotten** — using transfer learning with **ResNet50V2**, served through a modern **Flask** web application with a bilingual (🇮🇩/🇬🇧) TailwindCSS interface.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-38B2AC?logo=tailwindcss&logoColor=white)

---

## ✨ Features

- 🔍 **4-class ripeness classification** (unripe · ripe · overripe · rotten) with softmax probability distribution
- 🛡️ **Non-banana object validation** — a MobileNetV2 (ImageNet) gate rejects images that do not contain a banana before classification
- ⚠️ **Low-confidence warning** when the model's confidence falls below 60%
- 🌐 **Bilingual interface** (Indonesian / English) with one-click language switching
- 📱 **Fully responsive** — desktop, tablet, and mobile (hamburger navigation)
- ⚡ **Real-time REST API** (`POST /predict`) returning label, confidence, per-class probabilities, description, handling recommendation, and storage advice

## 🧠 Model & Results

| Item | Detail |
|---|---|
| Architecture | ResNet50V2 (transfer learning from ImageNet) |
| Training strategy | 2-phase: feature extraction → fine-tuning |
| Input | 224 × 224 RGB |
| Dataset | [Banalyzer — Banana Ripeness Classification](https://www.kaggle.com/datasets/iamchaarles/banalyzer-banana-ripeness-classification-dataset) (1,200 images, 4 balanced classes) |
| **Test accuracy** | **91.67%** (120 held-out test images, 30 per class) |

Per-class accuracy on the test evaluation:

| Class | Accuracy |
|---|---|
| Rotten | 100% |
| Unripe | 100% |
| Ripe | 86.67% |
| Overripe | 80% |

<p align="center">
  <img src="training_results/confusion_matrix.png" width="46%" alt="Confusion Matrix">
  <img src="training_results/training_curves.png" width="52%" alt="Training Curves">
</p>

## 🏗️ System Flow

```
Image upload → Object validation (MobileNetV2 gate) → Preprocessing (224×224)
            → Inference (ResNet50V2) → Softmax probabilities → Result + recommendations
```

## 📂 Project Structure

```
bananavision/
├── app.py                  # Flask backend: routes, validation gate, inference
├── train.py                # Training script (2-phase transfer learning + evaluation)
├── uji_batch.py            # Batch evaluation & preprocessing-mode verification
├── templates/
│   └── index.html          # Bilingual TailwindCSS frontend
├── static/                 # Logo, icon, hero image
├── training_results/       # Confusion matrix, training curves, classification report
└── requirements.txt
```

## 🚀 Getting Started

> **Note:** the trained model (`banana_model.keras`, ~101 MB) is **not included** in this repository due to GitHub's file-size limit. Train it yourself in a few minutes on a GPU (see step 3).

**1. Clone & install**

```bash
git clone https://github.com/lucqman24/bananavision.git
cd bananavision
python -m venv venv
venv\Scripts\activate        # Windows  ·  source venv/bin/activate on Linux/Mac
pip install -r requirements.txt
```

**2. Get the dataset**

Download the [Banalyzer dataset](https://www.kaggle.com/datasets/iamchaarles/banalyzer-banana-ripeness-classification-dataset) from Kaggle and arrange it as:

```
dataset/
├── train/ (unripe · ripe · overripe · rotten)
└── test/  (optional)
```

**3. Train the model** *(Google Colab T4 GPU recommended — ±20–40 minutes)*

```bash
python train.py --data_dir dataset --epochs 15 --fine_tune_epochs 10
```

This produces `banana_model.keras`, `class_names.json`, and evaluation artifacts in `training_results/`.

**4. Run the web app**

```bash
python app.py
```

Open **http://127.0.0.1:5000** — upload a banana image and get an instant ripeness analysis. 🍌

## ⚠️ Limitations & Future Work

The model achieves 91.67% accuracy on in-distribution test images. Performance decreases on out-of-distribution photos (complex backgrounds, multi-object compositions) — a common CNN limitation known as **domain shift**. Planned improvements: expanding training-data diversity (multi-dataset training), stronger augmentation, and deployment to a public host.

## 👤 Author

**Lukman Hidayat** — © 2026 BananaVision. All rights reserved.

*Built with TensorFlow · Flask · TailwindCSS · JavaScript*
