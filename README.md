# Diabetic Retinopathy Detection Using Deep Learning

## Project Overview

Diabetic Retinopathy (DR) is an eye disease associated with diabetes that can affect vision. Early identification and appropriate grading can help support timely medical assessment.

This project explores the use of Deep Learning and Convolutional Neural Networks (CNNs) to classify retinal fundus images into five diabetic retinopathy severity levels.

Beyond basic classification, the long-term research direction is to investigate prediction reliability through retinal image quality assessment, uncertainty estimation and selective prediction.

## Research Objective

The primary objective is to develop a reliable deep learning-based approach for diabetic retinopathy grading.

The research investigates:

- Five-class diabetic retinopathy classification.
- Improving classification performance under class imbalance.
- Retinal image quality assessment.
- Uncertainty estimation for model predictions.
- Selective prediction to flag potentially unreliable outputs for human review.
- Generalization under cross-dataset domain shift.

## Dataset

**Dataset:** APTOS 2019 Blindness Detection

The dataset contains retinal fundus images categorized into five severity grades:

| Label | Severity |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

Dataset details:

- Total training images: 3,662
- Training split: 2,563
- Validation split: 549
- Test split: 550

The dataset is not included in this repository. Each team member must obtain it separately from the original dataset source and follow its applicable terms.

## Technology Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Git and GitHub

## Baseline CNN Model

A custom CNN architecture was developed as the initial classification model.

Architecture components:

1. Input layer (256 × 256 × 3)
2. Convolutional layers with ReLU activation
3. Batch Normalization
4. Max Pooling
5. Global Average Pooling
6. Fully Connected Dense Layer
7. Dropout
8. Softmax output layer with five classes

Model details:

- Input image size: 256 × 256
- Number of classes: 5
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Sparse Categorical Crossentropy
- Class weighting: Applied to address class imbalance
- Planned training: 30 epochs
- Total parameters: 111,301

## Baseline Results

The selected baseline checkpoint was evaluated on the held-out test split.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 67.45% |
| Macro F1-score | 0.49 |
| Weighted F1-score | 0.68 |
| Quadratic Weighted Kappa | 0.719 |

### Class-wise F1-score

| DR Grade | F1-score |
|---|---:|
| No DR | 0.94 |
| Mild | 0.49 |
| Moderate | 0.46 |
| Severe | 0.29 |
| Proliferative DR | 0.26 |

The baseline model performs better on the No DR class than on the more advanced severity classes. This highlights the need for further investigation into class imbalance and prediction reliability.

## Project Structure

```text
Diabetic_Retinopathy_Project/
│
├── dataset/
│   ├── train_images/
│   └── train.csv
│
├── models/
│   ├── baseline_best.keras
│   ├── baseline_continuation_best.keras
│   └── baseline_final_best.keras
│
├── notebooks/
│   └── DR_Detection_Development.ipynb
│
├── results/
│   ├── baseline_classification_report.csv
│   └── baseline_confusion_matrix.csv
│
├── src/
│
├── .gitignore
└── README.md
```

Note: The dataset directory is excluded from GitHub and must be created locally.

## Research Roadmap

The project will be developed in the following stages:

- [x] Dataset preparation and preprocessing
- [x] Baseline CNN architecture development
- [x] Baseline model training
- [x] Baseline evaluation
- [ ] Improved CNN using transfer learning and other suitable techniques
- [ ] Retinal image quality assessment
- [ ] Uncertainty estimation
- [ ] Quality-conditioned selective prediction
- [ ] Cross-dataset evaluation
- [ ] Final comparative analysis

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/prathikasavusani/Diabetic_Retinopathy_Project_V2.git
cd Diabetic_Retinopathy_Project_V2
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn jupyter
```

### 4. Prepare the dataset

Download the APTOS 2019 dataset separately and organize the training files as follows:

```text
dataset/
├── train_images/
└── train.csv
```

### 5. Run the notebook

Open the following notebook in VS Code or Jupyter:

`notebooks/DR_Detection_Development.ipynb`

Run the cells sequentially after configuring the dataset paths and Python environment.

## Team Collaboration

This repository is maintained as a collaborative academic research project.

Team members can contribute through:

- Model development and experimentation.
- Dataset analysis and preprocessing.
- Performance evaluation.
- Image quality assessment.
- Uncertainty estimation.
- Documentation and research analysis.

Contributions and improvements should be committed with clear Git commit messages.

## Important Disclaimer

This project is an academic research prototype intended for educational and experimental purposes. It is not a clinically validated diagnostic system and must not be used to diagnose patients or make medical decisions. Predictions require appropriate professional medical assessment.

---

**Project:** Diabetic Retinopathy Detection Using Deep Learning  
**Repository:** [Diabetic_Retinopathy_Project_V2](https://github.com/prathikasavusani/Diabetic_Retinopathy_Project_V2)