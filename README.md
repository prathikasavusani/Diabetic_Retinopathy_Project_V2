# Diabetic Retinopathy Grading Using Deep Learning

## Project Overview

Diabetic Retinopathy (DR) is an eye disease associated with diabetes that can affect vision. Early identification and appropriate grading can support timely medical assessment.

This project explores deep learning techniques for classifying retinal fundus images into five diabetic retinopathy severity levels using Convolutional Neural Networks (CNNs) and transfer learning.

Beyond conventional classification, the project investigates prediction reliability through retinal image quality assessment, uncertainty estimation using Monte Carlo Dropout, and confidence-based selective prediction.

The objective is to study not only how accurately a model classifies retinal images, but also how prediction confidence and image characteristics can help identify potentially unreliable predictions.

## Research Objectives

The project investigates:

- Five-class diabetic retinopathy grading.
- CNN-based image classification.
- Transfer learning using MobileNetV2.
- Handling class imbalance through class weighting and balanced sampling.
- Retinal image quality assessment.
- Prediction uncertainty estimation using Monte Carlo Dropout.
- Confidence-based selective prediction.
- Model reliability under potential dataset and image-quality variations.

## Dataset

**Dataset:** APTOS 2019 Blindness Detection

The dataset contains 3,662 retinal fundus images categorized into five diabetic retinopathy severity levels.

| Label | Severity |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

### Dataset Distribution

| Split | Number of Images |
|---|---:|
| Training | 2,563 |
| Validation | 549 |
| Testing | 550 |
| **Total** | **3,662** |

The dataset was divided using stratified splitting with a fixed random seed.

**Note:** The dataset is not included in this repository. Users must obtain it separately from its original source and follow the applicable dataset terms.

## Technology Stack

- Python 3.11
- TensorFlow and Keras
- MobileNetV2
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Git and GitHub

## Project Methodology

The project follows multiple experimental stages.

### 1. Baseline CNN Classification

A custom CNN was developed as the initial diabetic retinopathy classification model.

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
- Total parameters: 111,301

### 2. MobileNetV2 Transfer Learning

MobileNetV2 was investigated to improve feature extraction and classification performance.

The following experiments were conducted:

- Frozen MobileNetV2 feature extraction.
- Fine-tuning of MobileNetV2.
- Adjusted class weights.
- Balanced sampling.

### MobileNetV2 Validation Results

| Experiment | Accuracy | Macro F1 | QWK |
|---|---:|---:|---:|
| Frozen MobileNetV2 | 70.86% | 0.5403 | 0.8104 |
| Fine-tuned MobileNetV2 | 77.05% | 0.6107 | **0.8500** |
| Adjusted Class Weights | **77.96%** | **0.6216** | 0.8353 |
| Balanced Sampling | 76.32% | 0.6107 | 0.8304 |

**Observation:**

The adjusted class-weight experiment achieved the highest validation accuracy and macro F1-score, while the fine-tuned model achieved the highest Quadratic Weighted Kappa.

These results indicate that different training strategies influence classification performance differently.

The adjusted class-weight model was selected for the subsequent uncertainty estimation experiment.

*Note: These MobileNetV2 results are validation results, not independent test results.*

### 3. Retinal Image Quality Assessment

Image quality characteristics were investigated using three image-based metrics:

- **Brightness:** Mean grayscale intensity within the retinal image region.
- **Contrast:** Standard deviation of grayscale intensity.
- **Sharpness:** Variance of the Laplacian.

These metrics were calculated for all 3,662 images.

The analysis investigated how image characteristics varied across the five DR severity grades.

Statistical analysis included:

- Kruskal–Wallis test.
- Pairwise Mann–Whitney U tests.
- Holm correction for multiple comparisons.

The analysis identified statistically significant differences in image-quality metric distributions across some DR grades.

This does not establish that image quality directly causes classification errors or that these metrics independently predict model reliability.

### 4. Uncertainty Estimation Using Monte Carlo Dropout

Monte Carlo Dropout was implemented to investigate prediction uncertainty.

Multiple stochastic forward passes were performed with dropout enabled while keeping the MobileNetV2 backbone in inference mode.

The experiment used:

- Selected model: Adjusted class-weight MobileNetV2.
- Validation images: 549.
- Monte Carlo passes: 10.

Uncertainty measures included:

- Predictive confidence.
- Predictive entropy.
- Expected entropy.
- Mutual information.

Experimental summary:

| Metric | Result |
|---|---:|
| Average confidence | 0.7881 |
| Average predictive entropy | 0.5361 |
| Average mutual information | 0.0789 |
| Minimum confidence | 0.3009 |
| Maximum confidence | 1.0000 |

These measures provide an experimental estimate of prediction uncertainty.

### 5. Confidence-Based Selective Prediction

Selective prediction was investigated to study the relationship between prediction confidence, accepted samples and classification performance.

Predictions below a selected confidence threshold are excluded from the accepted set and can be considered for further review.

Validation results:

| Confidence Threshold | Coverage | Accuracy | Macro F1 |
|---|---:|---:|---:|
| 0.50 | 84.88% | 83.05% | 0.6594 |
| 0.60 | 75.05% | 87.38% | 0.7151 |
| 0.70 | 63.57% | 91.12% | 0.7355 |
| 0.80 | 54.46% | 94.65% | 0.8420 |
| 0.90 | 46.45% | 96.08% | 0.8193 |
| 0.95 | 41.17% | 97.79% | 0.5200 |

**Observation:**

Increasing the confidence threshold generally reduces coverage while increasing the accuracy of accepted predictions.

At a threshold of 0.80:

- Accepted images: 299
- Referred images: 250
- Coverage: 54.46%
- Accuracy: 94.65%
- Macro F1-score: 0.8420

This demonstrates the trade-off between prediction coverage and classification performance.

The threshold is an exploratory operating point, not a clinically validated decision threshold.

## Baseline CNN Results

The baseline CNN was evaluated on the held-out test split.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 67.45% |
| Macro F1-score | 0.49 |
| Weighted F1-score | 0.68 |
| Quadratic Weighted Kappa | 0.7187 |

### Class-wise F1-score

| DR Grade | F1-score |
|---|---:|
| No DR | 0.94 |
| Mild | 0.49 |
| Moderate | 0.46 |
| Severe | 0.29 |
| Proliferative DR | 0.26 |

The baseline model performed better on the No DR class than on the more advanced severity classes, highlighting the challenges associated with class imbalance.

*Note: Baseline test results and MobileNetV2 validation results are reported separately and should not be interpreted as a direct test-set comparison.*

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
│   ├── baseline_final_best.keras
│   └── mobilenetv2_adjusted_weights_best.keras
│
├── notebooks/
│   ├── DR_Detection_Development.ipynb
│   ├── DR_Improved_Model_Experiments.ipynb
│   └── DR_Image_Quality_Assessment.ipynb
│
├── results/
│   ├── baseline_classification_report.csv
│   ├── baseline_confusion_matrix.csv
│   ├── image_quality_metrics.csv
│   ├── mc_dropout_uncertainty_results.csv
│   ├── mobilenetv2_experiment_comparison.csv
│   ├── selective_prediction_results.csv
│   ├── brightness_by_dr_grade.png
│   ├── contrast_by_dr_grade.png
│   ├── sharpness_by_dr_grade.png
│   ├── mc_dropout_confidence_distribution.png
│   ├── mc_dropout_uncertainty_distribution.png
│   ├── mobilenetv2_experiment_comparison.png
│   ├── selective_prediction_accuracy_coverage.png
│   └── splits/
│       ├── train_split.csv
│       ├── val_split.csv
│       └── test_split.csv
│
├── src/
├── .gitignore
└── README.md
```

The dataset and selected experimental artifacts are excluded from GitHub where appropriate. Additional model checkpoints and raw Monte Carlo prediction arrays are retained locally.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/prathikasavusani/Diabetic_Retinopathy_Project_V2.git
cd Diabetic_Retinopathy_Project_V2
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn jupyter
```

### 4. Prepare the Dataset

Download the APTOS 2019 dataset separately and organize the files:

```text
dataset/
├── train_images/
└── train.csv
```

### 5. Run the Notebooks

Open the notebooks in VS Code or Jupyter and execute them sequentially after configuring the dataset paths and Python environment.

| Notebook | Purpose |
|---|---|
| `DR_Detection_Development.ipynb` | Baseline CNN development and evaluation |
| `DR_Improved_Model_Experiments.ipynb` | MobileNetV2, uncertainty estimation and selective prediction |
| `DR_Image_Quality_Assessment.ipynb` | Retinal image quality analysis |

The MobileNetV2 experiment notebook requires the selected model checkpoint in the `models/` directory.

## Research Progress

- [x] Dataset preparation and preprocessing
- [x] Baseline CNN architecture development
- [x] Baseline model training and evaluation
- [x] MobileNetV2 transfer learning
- [x] Fine-tuning experiments
- [x] Class-weight adjustment
- [x] Balanced sampling experiment
- [x] Retinal image quality assessment
- [x] Statistical analysis of image quality metrics
- [x] Monte Carlo Dropout uncertainty estimation
- [x] Confidence-based selective prediction
- [x] Experimental result visualization
- [ ] Combined quality-conditioned selective prediction pipeline
- [ ] External cross-dataset evaluation
- [ ] Further reliability and generalization analysis

## Limitations and Future Work

The current research prototype has several limitations:

1. Experiments were conducted using the APTOS 2019 dataset only.
2. Cross-dataset generalization has not yet been evaluated.
3. Image quality analysis and selective prediction were investigated separately; their combined effectiveness has not yet been demonstrated.
4. Monte Carlo Dropout uncertainty estimation used ten stochastic forward passes.
5. Selective prediction thresholds were explored using validation data and are not clinically validated.
6. Performance varies across DR severity classes, particularly for minority classes.
7. Patient-level independence of the dataset splits has not been independently verified.

Future work will investigate combining image-quality information with uncertainty-based selective prediction and evaluating the approach on independent datasets.

## Important Disclaimer

This project is an academic research prototype intended for educational and experimental purposes.

It is not a clinically validated diagnostic system and must not be used to diagnose patients or make medical decisions. All medical decisions require appropriate assessment by qualified healthcare professionals.

---

**Project:** Diabetic Retinopathy Grading Using Deep Learning

**Repository:** [Diabetic_Retinopathy_Project_V2](https://github.com/prathikasavusani/Diabetic_Retinopathy_Project_V2)

**Research Focus:** CNN Classification, Transfer Learning, Image Quality Assessment, Uncertainty Estimation and Selective Prediction.