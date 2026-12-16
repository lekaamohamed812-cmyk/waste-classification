# Waste and Recycling Classification with Transfer Learning

**Course:** Basic of AI Skills — Team Project
**Track:** Computer Vision (image classification)
**Project idea:** #6 — Waste and Recycling Classification
**Team size:** 6 students → 6 pretrained models + 2 baselines

> Replace every `<<FILL: ...>>` with your real information before submitting, and delete this line.

---

## 1. Project description

Sorting waste correctly is the first step of recycling. In this project we build, train, evaluate and compare deep learning models that classify a photo of a waste item into one of **6 recycling categories**: cardboard, glass, metal, paper, plastic and trash.

We compare **6 pretrained CNN architectures** (transfer learning: feature extraction first, then fine-tuning) against **2 baselines trained from scratch** (an MLP and a small custom CNN). We explain the models' behaviour with **Grad-CAM**, and discuss the trade-off between accuracy, model size and speed.

**Main challenges of the dataset:** small dataset (about 2.5K images), strong class imbalance (the `trash` class is only about 5%), and visually similar classes (e.g. paper/cardboard, glass/plastic).

## 2. Dataset

| Item | Value |
|---|---|
| Name | TrashNet (`dataset-resized` version) |
| Source | <<FILL: Kaggle dataset link you used>> |
| Classes | cardboard, glass, metal, paper, plastic, trash |
| Image format | JPG, 512×384, RGB |
| Images in the original folder | 2,527 |
| Exact duplicates removed | 3 (each duplicate pair was stored in two different classes: label noise) |
| Images used | 2,524 |

**Class distribution (original folder):**

| Class | Images |
|---|---|
| paper | 594 |
| glass | 501 |
| plastic | 482 |
| metal | 410 |
| cardboard | 403 |
| trash | 137 |

The imbalance ratio (largest / smallest class) is about 4.3.

![Class distribution](docs/class_distribution.png)
![Sample images](docs/sample_images.png)

**Dataset variant / class subset:** we use all 6 classes of the full `dataset-resized` folder. <<FILL: change this line if your team used a subset>>

### Train / validation / test split

- Stratified split **70% / 15% / 15%**, random seed **42**.
- Train = 1,766 images, validation = 379, test = 379.
- The `trash` class has 96 / 20 / 21 images in train / validation / test.
- The split is saved once in `data/split.csv` and **loaded by every notebook**, so all models use exactly the same images.
- The test set is used **only for the final evaluation** of each model.

![Split distribution](docs/split_distribution.png)

## 3. Preprocessing and augmentation

| Step | Details |
|---|---|
| Resize | 512×384 → 224×224 |
| Normalization | ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` |
| OpenCV technique | **CLAHE** (clip limit 2.0, tile grid 8×8) applied on the L channel of the LAB color space, so colors are preserved |
| Augmentation (training set only) | RandomResizedCrop (scale 0.7–1.0), horizontal flip, vertical flip, rotation up to 20°, color jitter (brightness, contrast, saturation) |
| Validation / test | Resize + CLAHE + normalization only, no randomness |
| Class imbalance | Class-weighted cross-entropy loss (weights computed from the training split, saved in `data/class_weights.json`) and macro-F1 as the main metric |

![CLAHE before and after](docs/clahe_before_after.png)
![Augmentation examples](docs/augmentation_examples.png)

All settings are saved in `data/preprocessing_config.json`.

## 4. Models

### Baselines (trained from scratch)

| Baseline | Description |
|---|---|
| MLP | Flatten (input resized to 64×64) → Linear(512) → Linear(256) → Linear(6), with ReLU and dropout |
| Custom CNN | 4 blocks of Conv(3×3) + BatchNorm + ReLU + MaxPool (32, 64, 128, 256 filters), global average pooling, dropout, Linear(6) |

### Pretrained models (transfer learning)

Each model is trained in two stages: (1) **feature extraction** (frozen backbone, new classification head), then (2) **fine-tuning** (unfreezing part or all of the backbone with a lower learning rate).

| # | Model | Team member | Notebook |
|---|---|---|---|
| 1 | <<FILL: e.g. ResNet50>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |
| 2 | <<FILL>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |
| 3 | <<FILL>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |
| 4 | <<FILL>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |
| 5 | <<FILL>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |
| 6 | <<FILL>> | <<FILL>> | `notebooks/<<FILL>>.ipynb` |

### Training protocol (same for all models, for a fair comparison)

| Setting | Value |
|---|---|
| Split | Same `data/split.csv` |
| Random seed | 42 |
| Batch size | 32 |
| Loss | Cross-entropy with class weights |
| Optimizer | Adam |
| Model selection | Best epoch by **validation** macro-F1 (early stopping) |
| Baselines budget | Max 20 epochs, patience 5, learning rate 1e-3 |
| Feature-extraction stage | <<FILL: epochs, learning rate>> |
| Fine-tuning stage | <<FILL: epochs, learning rate, which layers are unfrozen>> |
| Hardware | <<FILL: e.g. Google Colab, T4 GPU>> |

## 5. Results

All numbers are measured on the **test set** (379 images). The values come from the JSON files in `results/`.

### 5.1 Comparison table

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Parameters | Size (MB) | Training time | Inference (ms/img) |
|---|---|---|---|---|---|---|---|---|
| MLP (baseline) | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| Custom CNN (baseline) | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 1>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 2>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 3>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 4>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 5>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |
| <<FILL: model 6>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> | <<FILL>> |

The full table is also saved in `results/` (<<FILL: name of the comparison CSV>>), and was produced by `notebooks/<<FILL: comparison notebook>>.ipynb`.

### 5.2 Performance graphs

<<FILL: insert your comparison graphs, for example>>

![Model comparison](docs/<<FILL: comparison_chart>>.png)
![Per-class recall of the baselines](docs/baselines_per_class_recall.png)

Training curves and confusion matrices of each model are in `docs/` (files named `<model>_curves.png` and `<model>_confusion_matrix.png`).

![MLP confusion matrix](docs/baseline_mlp_confusion_matrix.png)
![Custom CNN confusion matrix](docs/baseline_custom_cnn_confusion_matrix.png)

### 5.3 Discussion: which model is best and why

<<FILL: write 1–2 short paragraphs from YOUR results. Answer these questions:>>

- Which model has the highest macro-F1? Which is the smallest? Which is the fastest?
- How much better are the pretrained models than the two baselines?
- What is the trade-off between accuracy, model size and inference speed? Which model would you deploy and why?
- Which classes are confused the most (see the confusion matrices)? How did the `trash` class perform?
- Did fine-tuning improve over feature extraction? By how much?

### 5.4 Error analysis

<<FILL: describe the most common mistakes of the best model (for example glass ↔ plastic, paper ↔ cardboard) and possible reasons: similar appearance, small dataset, label noise.>>

## 6. Explainability (Grad-CAM)

We use Grad-CAM to see which image regions the model uses for its decision, on **correct and incorrect predictions**.

<<FILL: insert 2–4 images from your Grad-CAM notebook, for example>>

![Grad-CAM correct predictions](docs/<<FILL: gradcam_correct>>.png)
![Grad-CAM wrong predictions](docs/<<FILL: gradcam_wrong>>.png)

<<FILL: one or two sentences: does the model look at the object itself or at the background? What happens on wrong predictions?>>

## 7. Bonus features

Keep only the sections you really implemented, and delete the others. Maximum bonus: 5 points.

### 7.1 Quantization / lightweight export (1 point)

<<FILL: which model you quantized or exported (dynamic or post-training quantization, ONNX), and the change in size, speed and accuracy>>

| Version | Size (MB) | Inference (ms/img) | Accuracy |
|---|---|---|---|
| Original | <<FILL>> | <<FILL>> | <<FILL>> |
| Quantized / ONNX | <<FILL>> | <<FILL>> | <<FILL>> |

### 7.2 FastAPI backend (1 point)

<<FILL: delete this section if not implemented, and adjust names to your real `api/app.py`>>

- Serves the best model, loaded **once at startup**.
- `GET /health` — health check.
- `POST /predict` — upload an image, returns the **top-3 classes with confidence**.
- The model can be selected with a parameter (`model=<model name>`).
- Invalid inputs (for example a file that is not an image) return a clear error.
- Interactive Swagger UI at `/docs`.

### 7.3 Small front end (1 point)

<<FILL: Streamlit / Gradio / HTML, and how to run it>>

### 7.4 Real-time webcam client (2 points)

<<FILL: how to run it, and a screenshot>>

## 8. Repository structure

```
waste-classification/
├── data/
│   ├── split.csv                    # fixed train / val / test split
│   ├── class_weights.json
│   ├── preprocessing_config.json
│   └── (images are NOT uploaded: see "Download the data" below)
├── notebooks/
│   ├── 00_data_eda_baselines.ipynb  # EDA, preprocessing, MLP and custom CNN baselines
│   ├── <<FILL: one notebook per pretrained model (6)>>
│   └── <<FILL: comparison / quantization notebooks>>
├── models/                          # saved weights (or a download link, see below)
├── results/                         # JSON metrics and test predictions of every model
├── docs/                            # figures used in this README
├── api/                             # FastAPI app and front end (bonus)
├── requirements.txt
└── README.md
```

## 9. Setup and how to run

### 9.1 Install

```bash
git clone <<FILL: repository URL>>
cd <<FILL: repository folder>>
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

### 9.2 Download the data

The images are not stored in the repository.

1. Download **TrashNet (dataset-resized)** from <<FILL: Kaggle dataset link>>.
2. Unzip it so the folder looks like this:

```
data/archive/dataset-resized/cardboard/...
data/archive/dataset-resized/glass/...
(and metal, paper, plastic, trash)
```

The notebooks find the `dataset-resized` folder automatically.

### 9.3 Run the notebooks

```bash
jupyter lab
```

Run the notebooks **in this order**:

1. `notebooks/00_data_eda_baselines.ipynb` (creates `data/split.csv`, trains the two baselines).
2. One notebook per pretrained model (any order).
3. <<FILL: comparison / quantization notebooks>>

Each notebook reads `data/split.csv`, so keep that file unchanged. The pretrained models were trained on <<FILL: Google Colab with a T4 GPU>>. On a CPU they run much slower.

### 9.4 Saved models

<<FILL: either "The trained weights are in `models/`" or paste the Google Drive download link here>>

### 9.5 Run the API (bonus)

<<FILL: delete if you did not implement the API>>

```bash
uvicorn api.app:app --reload
```

Then open http://127.0.0.1:8000/docs to test the API with the Swagger UI.

## 10. Team roles

| Member | Role | Model notebook | GitHub username |
|---|---|---|---|
| <<FILL: name>> | Data acquisition and preprocessing | <<FILL>> | <<FILL>> |
| <<FILL: name>> | Baselines (MLP and custom CNN) | <<FILL>> | <<FILL>> |
| <<FILL: name>> | Evaluation and comparison | <<FILL>> | <<FILL>> |
| <<FILL: name>> | Explainability (Grad-CAM) | <<FILL>> | <<FILL>> |
| <<FILL: name>> | Bonus features (API, front end, real-time) | <<FILL>> | <<FILL>> |
| <<FILL: name>> | Documentation and GitHub management | <<FILL>> | <<FILL>> |

Every member trained one pretrained model in a separate notebook and contributed with their own commits.

## 11. References

- TrashNet dataset: <<FILL: link or citation>>
- PyTorch / torchvision pretrained models: https://pytorch.org/vision/stable/models.html
- Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017.
- CLAHE: Zuiderveld, "Contrast Limited Adaptive Histogram Equalization", Graphics Gems IV, 1994.
