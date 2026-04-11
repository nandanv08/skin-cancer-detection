# 🔬 Skin Cancer AI Detection System
### Built with PyTorch · ResNet50/EfficientNet · Grad-CAM · Streamlit · HAM10000

---

## 📁 Project Structure

```
skin_cancer_detection/
│
├── 📓 SkinCancerDetection_Colab.ipynb   ← Main Colab notebook (run this first)
│
├── 📂 src/
│   ├── preprocessing.py    ← Dataset loading, augmentation, quality checks
│   ├── training.py         ← Model building, training loop, evaluation
│   ├── prediction.py       ← Single-image inference, Grad-CAM, risk assessment
│   └── app.py              ← Streamlit web application (UI)
│
├── 📂 checkpoints/          ← Saved model weights (created after training)
│   ├── best_model.pth
│   ├── training_history.png
│   └── confusion_matrix.png
│
├── 📂 dataset_binary/       ← Organised dataset (created by preprocessing)
│   ├── train/
│   │   ├── benign/
│   │   └── malignant/
│   └── val/
│       ├── benign/
│       └── malignant/
│
├── requirements.txt
└── README.md
```

---

## 🚀 Step-by-Step Run Guide

### ════════════════════════════════════════
### PART A — Google Colab (Recommended for Training)
### ════════════════════════════════════════

#### STEP 1 ▸ Open Google Colab
1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload Notebook**
3. Upload `SkinCancerDetection_Colab.ipynb`

#### STEP 2 ▸ Enable GPU
```
Runtime → Change runtime type → Hardware accelerator → GPU (T4)
```
> ⚡ GPU makes training ~10–20x faster. Always use it!

#### STEP 3 ▸ Run Cell by Cell

| Cell | What it does |
|------|-------------|
| **Step 0** | Installs all libraries |
| **Step 1** | Uploads and unzips your HAM10000.zip |
| **Step 2** | Organises images into Benign/Malignant folders |
| **Step 3** | Defines preprocessing and augmentation |
| **Step 4** | Builds ResNet50 with transfer learning |
| **Step 5** | Trains the model (30 epochs, ~45–90 min on GPU) |
| **Step 6** | Evaluates accuracy, F1, confusion matrix |
| **Step 7** | Predicts on a single test image |
| **Step 8** | Generates Grad-CAM heatmap |
| **Step 9** | Downloads trained model to your computer |
| **Step 10** | Runs Streamlit UI (optional) |

#### STEP 4 ▸ Upload HAM10000 Dataset
When prompted by Step 1, a file picker will appear.
Select your **HAM10000.zip** file and wait for upload to complete.

> **Tip:** If your internet is slow, mount Google Drive first and use the Drive path option.

---

### ════════════════════════════════════════
### PART B — Local Machine (Run Streamlit App)
### ════════════════════════════════════════

#### Prerequisites
- Python 3.9 or higher
- pip
- (Optional) NVIDIA GPU with CUDA for faster inference

#### STEP 1 ▸ Clone or Download the Project
```bash
# If using git
git clone https://github.com/your-repo/skin-cancer-detection.git
cd skin_cancer_detection

# Or just download and extract the zip
```

#### STEP 2 ▸ Create a Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

#### STEP 3 ▸ Install Dependencies
```bash
pip install -r requirements.txt
```

> If you get CUDA errors, install the CPU version of PyTorch:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

#### STEP 4 ▸ Place Trained Model
After downloading `best_model.pth` from Colab:
```bash
mkdir -p checkpoints
# Copy best_model.pth into the checkpoints/ folder
```

#### STEP 5 ▸ Run the Streamlit App
```bash
cd src
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🧩 Module Usage (Python API)

### Organise Dataset
```python
from src.preprocessing import organize_binary

organize_binary(
    raw_folder="ham10000_raw",
    csv_path="ham10000_raw/HAM10000_metadata.csv",
    out_folder="dataset_binary"
)
```

### Build & Train Model
```python
from src.training import build_model, train_model, get_dataloaders

train_loader, val_loader, class_to_idx = get_dataloaders(
    dataset_root="dataset_binary",
    batch_size=32
)

model = build_model(arch="resnet50", num_classes=2)

history = train_model(
    model, train_loader, val_loader,
    num_epochs=30, lr=1e-4,
    save_dir="checkpoints"
)
```

### Predict on a Single Image
```python
from src.prediction import predict, print_prediction
from PIL import Image

img = Image.open("test_lesion.jpg")
result = predict(model, img, class_names=["Benign", "Malignant"])
print_prediction(result, patient={"name": "John", "age": 45, "gender": "Male"})
```

### Generate Grad-CAM
```python
from src.prediction import plot_gradcam

fig = plot_gradcam(model, img, result, arch="resnet50")
fig.savefig("gradcam_output.png")
```

---

## 📊 Expected Results

| Metric | Binary (ResNet50) | Binary (EfficientNet-B3) |
|--------|------------------|--------------------------|
| Accuracy | ~85–90% | ~88–93% |
| F1-Score | ~82–88% | ~86–91% |
| Recall (Malignant) | ~80–87% | ~85–92% |

> Results depend on hardware, epochs, and random seed. GPU training for 30 epochs recommended.

---

## 🏗️ Architecture Comparison

| Model | Accuracy | Speed | Best For |
|-------|----------|-------|----------|
| `resnet18` | ★★★☆☆ | ⚡⚡⚡ | Quick experiments |
| `resnet50` | ★★★★☆ | ⚡⚡ | Best balance ← Recommended |
| `efficientnet_b3` | ★★★★★ | ⚡ | Maximum accuracy |

---

## 🎯 Risk Assessment System

| Risk Level | Malignant Probability | Recommendation |
|------------|----------------------|----------------|
| 🟢 LOW | 0 – 40% | Monthly self-check, annual dermatologist visit |
| 🟡 MEDIUM | 40 – 70% | Dermatologist appointment within 2–4 weeks |
| 🔴 HIGH | 70 – 100% | URGENT — specialist referral immediately |

---

## 🔥 Grad-CAM (Explainable AI)

Grad-CAM generates a heatmap showing **which pixels influenced the model's decision**.

- 🔴 **Red** = High attention (model focused here)
- 🔵 **Blue** = Low attention
- This helps doctors verify the AI is analysing the **lesion**, not background skin or hair artifacts.

---

## 🗂️ HAM10000 Disease Classes

| Code | Full Name | Category |
|------|-----------|----------|
| `mel` | Melanoma | 🔴 Malignant |
| `bcc` | Basal Cell Carcinoma | 🔴 Malignant |
| `akiec` | Actinic Keratoses | 🔴 Malignant |
| `nv` | Melanocytic Nevi | 🟢 Benign |
| `bkl` | Benign Keratosis | 🟢 Benign |
| `df` | Dermatofibroma | 🟢 Benign |
| `vasc` | Vascular Lesions | 🟢 Benign |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `CUDA out of memory` | Reduce `batch_size` to 16 or 8 |
| `ModuleNotFoundError: timm` | `pip install timm` |
| `CSV not found` | Check `ham10000_raw/` folder — CSV may be in a sub-folder |
| `Images not found` | HAM10000 has images in two zip files — make sure both are extracted |
| Streamlit app blank | Check `model_path` in sidebar matches your `.pth` file location |
| Low accuracy (<70%) | Train for more epochs; check class weights are applied |

---

## ⚠️ Disclaimer

> This AI system is designed as a **clinical screening aid** — not a replacement for
> professional medical diagnosis. All predictions must be reviewed by a qualified
> dermatologist or oncologist. **Never make treatment decisions based solely on AI output.**

---

## 📚 References

- **HAM10000 Dataset**: Tschandl, P. et al. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." *Scientific Data* (2018)
- **ResNet**: He, K. et al. "Deep Residual Learning for Image Recognition." *CVPR* (2016)
- **EfficientNet**: Tan, M. & Le, Q. "EfficientNet: Rethinking Model Scaling." *ICML* (2019)
- **Grad-CAM**: Selvaraju, R. et al. "Grad-CAM: Visual Explanations from Deep Networks." *ICCV* (2017)

---

Built with ❤️ for medical AI education. Good luck with your major project! 🎓
# skin-cancer-detection
