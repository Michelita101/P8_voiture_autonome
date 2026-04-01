# 🚗 Projet 8 — Segmentation d’images pour voiture autonome

This project focuses on developing an image segmentation model embedded in a computer vision system for autonomous vehicles.

This repository contains the **modeling and experimentation (R&D) part** of Project 8 from the *AI Engineer* program (OpenClassrooms).

It covers the full **research and development workflow** related to semantic image segmentation for autonomous driving perception.

👉 The **production layer** (FastAPI, Streamlit, Docker, live demo) is intentionally isolated and available in a dedicated repository:  
➡️ https://github.com/Michelita101/PROJET8_PROD

---

## 🎯 Technical Objectives

- Explore and manipulate a large-scale image segmentation dataset (**Cityscapes**).
- Design and compare multiple segmentation architectures:
  - U-Net (baseline)
  - U-Net with backbone
  - DeepLabV3+ without data augmentation
  - DeepLabV3+ with data augmentation
- Build a preprocessing and data augmentation pipeline.
- Evaluate model performance using appropriate metrics:
  - Pixel Accuracy
  - IoU / mIoU (Intersection over Union)
  - Dice Coefficient (optional)
- Analyze trade-offs between **performance, model complexity, and inference time**.
- Select a final model suitable for production deployment.
- Ensure experiment tracking and reproducibility using **MLflow**.

---

## 🗂️ Dataset

The project is based on the **Cityscapes** dataset, organized by cities.

During exploration, it was observed that all masks in the original *test* split were empty. To ensure proper evaluation, the validation set was therefore **re-split into two subsets**:
- `val_half`: used for validation during training
- `test_val`: used as a surrogate test set

The segmentation task is formulated with **8 semantic classes**, aligned with embedded perception constraints.

### Image and Mask Format

Input images are RGB images extracted from the Cityscapes dataset and resized to a fixed resolution (256 x 512) compatible with embedded inference constraints.

Ground-truth masks are encoded as **single-channel images**, where each pixel value corresponds to a semantic class index.

This representation enables:
- efficient memory usage,
- direct compatibility with multi-class segmentation losses,
- straightforward visualization and post-processing.

All preprocessing steps ensure a strict alignment between input images and corresponding masks throughout training and evaluation.

---

## 🧠 Modeling Approach

Several architectures were implemented, trained, and compared:

- **U-Net** (baseline)
- **U-Net + ResNet50 backbone**
- **DeepLabV3+ without data augmentation**
- **DeepLabV3+ with data augmentation**

The **DeepLabV3+ architecture was implemented manually**, mainly for compatibility and fine control over the model components.

Only the final DeepLabV3+ model was trained with **data augmentation**, using the **Albumentations** library.

This allowed a controlled evaluation of the impact of augmentation on:
- performance metrics (mIoU, Dice, Pixel Accuracy)
- model generalization and robustness

The entire modeling pipeline is implemented using **TensorFlow / Keras**.

### Loss Function

A **custom loss function** was implemented specifically for this project.

The loss combines spatial and class-level information to better handle the constraints of semantic segmentation, and was designed to align with the evaluation metrics used during model comparison.

Implementing a custom loss function allowed:
- better control over optimization behavior,
- consistency between training objectives and evaluation criteria,
- improved convergence stability for the final DeepLabV3+ model.

---

## 📊 Experiments & Evaluation

Model performance was primarily assessed using:
- **mIoU (mean Intersection over Union)** as the main selection metric

Additional analyses include:
- qualitative visual comparisons between predicted masks and ground-truth masks
- side-by-side evaluation of segmentation outputs
- comparison tables across architectures

Both **quantitative metrics and visual inspections** were used to guide model selection.

### Evaluation Metrics

Model performance was primarily evaluated using **mIoU (mean Intersection over Union)**, which is well suited for multi-class semantic segmentation tasks and provides a robust measure of spatial overlap between predictions and ground-truth masks.

In addition, a **Dice coefficient** was implemented and computed manually for further analysis. Although closely related to IoU, Dice is more sensitive to class imbalance and provides complementary insight, especially for smaller structures.

Both metrics were used to:
- compare segmentation quality across architectures,
- support model selection decisions,
- validate qualitative observations from visual inspections.

---

## 🏆 Final Model Selection

The final retained model is:
- **DeepLabV3+ with ResNet50 backbone**
- trained with data augmentation
- selected based on superior mIoU performance and qualitative robustness

Although the performance gain brought by data augmentation remains moderate in terms of raw metrics, it significantly improves the model robustness and generalization capacity.

This makes the augmented DeepLabV3+ model more suitable for real-world deployment scenarios.

---

## 📁 Project Structure (Simplified)

```text
P8_voiture_autonome/
├── data/              # Local data (images, masks – not versioned)
├── notebooks/         # Jupyter notebooks for exploration and training
├── src/
│   ├── models/        # Model architectures and training logic
│   └── utils/         # Shared utility functions
├── reports/           # Technical report, figures, analyses
├── models/            # Trained model artifacts (not versioned)
├── mlruns/  n         # MLflow tracking directory (not versioned)
├── environment.yml.   # Conda environment for modeling
├── README.md
└── .gitignore
```

*ℹ️ The serving components (FastAPI API and Streamlit application) have been deliberately isolated in a dedicated production repository in order to maintain a clear separation between R&D and deployment: https://github.com/Michelita101/PROJET8_PROD*

---

## 🔁 Experiment Tracking & Reproducibility

Experiments were tracked using **MLflow**, including:
- model configurations
- training runs
- performance metrics
- comparative analysis between architectures  

This allows transparent model selection and reproducibility of results.

---

## 🚀 Production Handoff

Once the final model was selected, it was exported and integrated into a production-ready pipeline including:
- a FastAPI inference service
- a Streamlit demonstration interface
- Docker and Docker Compose for orchestration

👉 This production setup is available here: https://github.com/Michelita101/PROJET8_PROD

---

## 👩‍💻 Author

Project developed by **Michèle Dewerpe**  

As part of the AI Engineer program — OpenClassrooms