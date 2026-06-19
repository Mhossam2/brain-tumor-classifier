# 🧠 Brain Tumor Classification Using Deep Learning

> ECE354 – Image and Video Processing | Nile University, Fall 2025

A deep learning system that classifies brain MRI scans into four categories — **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor** — using transfer learning with ResNet50 and advanced image preprocessing.

---

## 🎯 Results at a Glance

| Stage | Dataset | Accuracy |
|-------|---------|----------|
| Initial Training | Clean (~7K images) | ~95% |
| Without Fine-Tuning | Noisy (12K+ images) | 73% |
| After Fine-Tuning | Noisy (12K+ images) | **97%** |

**Post-fine-tuning class performance:**

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Glioma | 0.97 | 0.94 | 0.96 |
| Meningioma | 0.96 | 0.93 | 0.95 |
| No Tumor | 0.97 | 1.00 | 0.98 |
| Pituitary | 0.96 | 0.99 | 0.98 |

---

## 🏗️ Pipeline Overview

```
MRI Input → Preprocessing (Denoise + CLAHE) → ResNet50 (frozen base)
         → Global Avg Pooling → Dropout(0.5) → Dense(4, softmax)
```

**Two-stage training:**
1. Train on clean dataset with CLAHE preprocessing (lr=1e-4, up to 15 epochs)
2. Fine-tune last 30 ResNet50 layers on noisy dataset (lr=5e-5, up to 5 epochs)

---

## 🔬 Preprocessing

**Clean Dataset** — CLAHE only:
```python
def clahe_and_to_rgb(image):
    img = image.astype(np.uint8)
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img) / 255.0
    rgb = cv2.cvtColor((enhanced * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return rgb.astype(np.float32)
```

**Noisy Dataset** — Fast Non-Local Means Denoising + CLAHE:
```python
def preprocess(image):
    img = image.astype(np.uint8)
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.fastNlMeansDenoising(img, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return preprocess_input(rgb.astype(np.float32))
```

---

## 📦 Datasets

| Dataset | Images | Source |
|---------|--------|--------|
| Clean | ~7,100 | [Kaggle – Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| Noisy | 12,000+ | [Mendeley Data](https://data.mendeley.com/datasets/zwr4ntf94j/5) |

> ⚠️ Datasets are not included in this repo. Download from the links above and place them under `data/clean/` and `data/noisy/`.

---

## ⚙️ Training Hyperparameters

| Parameter | Initial Training | Fine-Tuning |
|-----------|-----------------|-------------|
| Batch Size | 32 | 16 |
| Learning Rate | 1e-4 | 5e-5 |
| Epochs | Up to 15 | Up to 5 |
| Optimizer | Adam | Adam |
| Frozen Layers | All but last 30 | All but last 30 |
| Input Size | 224×224 | 224×224 |
| Callbacks | EarlyStopping, ModelCheckpoint | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |

---

## 🚀 Getting Started

```bash
git clone https://github.com/Mhossam2/brain-tumor-classification.git
cd brain-tumor-classification
pip install -r requirements.txt
```

**Test a single image:**
```bash
python Model_testing.py
# Select option 1 → enter image path
```

**Evaluate on full test set:**
```bash
python Model_testing.py
# Select option 2
```

---

## 📁 Project Structure

```
brain-tumor-classification/
├── data/
│   ├── clean/          # ~7K clean MRI images (download separately)
│   └── noisy/          # 12K+ noisy MRI images (download separately)
├── models/
│   ├── model_clean.h5  # Trained on clean dataset
│   └── model_finetuned.h5  # Fine-tuned on noisy dataset
├── preprocessing.py    # CLAHE and denoising functions
├── train.py            # Training and fine-tuning script
├── Model_testing.py    # Inference script with CLI menu
├── evaluate.py         # Metrics, confusion matrix, curves
├── requirements.txt
└── README.md
```

---

## 👥 Team

| Names
| Omar Ahmed Awad | Youssef Tamer | Youssef Hazem Ali | Mohanned Hossam

---

## 📄 License

This project was developed for academic purposes at Nile University.