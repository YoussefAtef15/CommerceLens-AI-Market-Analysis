# ⚕️ DiaMeal AI — Diabetic Meal Risk Analyzer

<div align="center">

![DiaMeal AI Banner](app/assets/logo.png)

**A production-grade multimodal deep learning platform for diabetic meal risk assessment**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## 🎯 Overview

DiaMeal AI is an AI-powered healthcare platform that analyzes meal risk for diabetic patients using **three complementary modalities**:

| Modality | Input | Model |
|---|---|---|
| 🖼️ **Image** | Meal photograph | CNN Encoder + Classifier |
| 🥗 **Nutrition** | Macro/micro-nutrients | MLP Encoder + Classifier |
| 🩺 **Clinical** | Patient health data | MLP Encoder + Classifier |
| ⚡ **Fusion** | All three combined | Multimodal Fusion MLP |

**Risk Classes:** `✅ Safe` · `⚠️ Risky` · `🚨 Dangerous`

---

## 🚀 Quick Start

### Option 1 — Run with batch script (Windows)
```bat
double-click run_app.bat
```

### Option 2 — Manual launch
```bash
# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app/app.py
```

The app opens at **http://localhost:8501**

---

## 📂 Project Structure

```
Diabetic_Meal_Analyzer/
├── app/
│   ├── app.py                   ← Landing page (Home)
│   ├── pages/
│   │   ├── 1_Image_Model.py     ← CNN image-only inference
│   │   ├── 2_Nutrition_Model.py ← MLP nutrition inference
│   │   ├── 3_Clinical_Model.py  ← MLP clinical inference
│   │   ├── 4_Fusion_Model.py    ← Multimodal fusion + comparison
│   │   └── 5_Analytics_Dashboard.py ← Charts & dataset explorer
│   ├── components/
│   │   ├── charts.py            ← Streamlit Plotly wrappers
│   │   ├── metrics.py           ← Metrics loader & cards
│   │   ├── prediction_card.py   ← Result card components
│   │   └── uploader.py          ← Image upload & preview
│   ├── utils/
│   │   ├── inference.py         ← Model loading + inference pipelines
│   │   ├── preprocessing.py     ← Image & tabular preprocessing
│   │   └── visualization.py     ← Plotly chart generators
│   ├── styles/
│   │   └── style.css            ← Dark futuristic UI theme
│   └── assets/                  ← Logo, background, animations
├── data/
│   ├── images/{safe,risky,dangerous}/  ← Meal images
│   ├── metadata/                       ← Train/test metadata CSVs
│   └── Diabetic Meal Nutrition Dataset.csv
├── models/
│   ├── image/{image_encoder.pth, image_classifier.pth}
│   ├── nutrition/{nutrition_encoder.pth, nutrition_classifier.pth, nutrition_scaler.pkl}
│   ├── clinical/{clinical_encoder.pth, clinical_classifier.pth, clinical_scaler.pkl}
│   └── fusion/fusion_model.pth
├── reports/
│   ├── confusion_matrix.png
│   ├── metrics.json
│   └── training_curves.png
├── notebooks/                   ← Training & EDA Jupyter notebooks
├── src/                         ← Data collection & preprocessing scripts
├── requirements.txt
└── run_app.bat
```

---

## 🧠 Model Architecture

### Encoder → Embedding → Classifier pipeline

```
Image (224×224×3)  ──→ CNN Encoder  ──→ 128-dim embedding ──→ ─┐
Nutrition (7 feats) ──→ MLP Encoder  ──→ 128-dim embedding ──→ Concat(384) → Fusion MLP → 3 classes
Clinical (14 feats) ──→ MLP Encoder  ──→ 128-dim embedding ──→ ─┘
```

### CNN Encoder
- 4 Conv blocks (32→64→128→256) with BatchNorm + ReLU
- AdaptiveAvgPool → Linear(256→128)

### Tabular MLP Encoder
- 3 Linear layers (256 → 128 → 128) with BatchNorm + Dropout

### Fusion MLP
- Input: 384-dim (concat of 3 × 128-dim embeddings)
- 3 hidden layers → 3-class softmax

---

## 📊 Dataset

- **526 labeled meal records** (scraped from AllRecipes)
- **Labels:** Safe / Risky / Dangerous (defined by nutritional thresholds)
- **Features:** calories, carbs, fat, protein, sugar, fiber, sodium
- **Clinical data:** 96,147 records from diabetes prediction dataset

---

## 🎨 UI Features

- 🌑 **Dark futuristic theme** (Glassmorphism + neon glows)
- ✨ **Animated cards** with hover glow effects
- 📊 **Interactive Plotly charts** (probability bars, radar, gauge, confusion matrix)
- 🎯 **Confidence meters** with animated progress bars
- 🔬 **Medical AI aesthetic** with Orbitron + Inter fonts
- 📱 **Responsive layout** for all screen sizes

---

## ⚙️ Requirements

```
streamlit>=1.32.0
torch>=2.1.0
torchvision>=0.16.0
Pillow>=10.2.0
numpy>=1.26.0
pandas>=2.2.0
scikit-learn>=1.4.0
plotly>=5.20.0
opencv-python-headless>=4.9.0
```

---

## 📝 Notes

- Models run on **CPU** by default (safe for all machines, no CUDA required)
- If `.pth` model files are missing, the app runs in **demo mode** with random weights
- The `reports/metrics.json` file is read by the Analytics Dashboard; if empty, demo metrics are shown
- All preprocessing (scaling, normalization) matches the training pipeline exactly

---

## 👥 Team

Built as a graduation project for the **Neural Networks & Deep Learning** course (2026).

---

*DiaMeal AI — AI-powered healthcare for a healthier tomorrow.*
