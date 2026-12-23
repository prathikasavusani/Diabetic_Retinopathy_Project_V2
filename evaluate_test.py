
import os
import cv2
import timm
import torch
import numpy as np
import pandas as pd
import albumentations as A

from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ---------------- CONFIGURATION ----------------

MODEL_NAME = "tf_efficientnet_b3.ns_jft_in1k"
IMG_SIZE = 300
NUM_FOLDS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_CSV = "results/splits/test_split.csv"
IMAGE_DIR = "dataset/train_images"

MODEL_DIR = "models/efficientnet_b3_ordinal"
THRESHOLD_PATH = "results/efficientnet_b3_ordinal/oof_thresholds.npy"

OUTPUT_DIR = "results/test_evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# ---------------- PREPROCESSING ----------------

cfg = timm.get_pretrained_cfg(MODEL_NAME)

transform = A.Compose([
    A.Normalize(mean=cfg.mean, std=cfg.std),
    ToTensorV2()
])

def preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    mask = gray > 7

    if mask.any():
        coords = np.argwhere(mask)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        image = image[
            y_min:y_max + 1,
            x_min:x_max + 1
        ]

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = transform(image=image)["image"]

    return tensor.unsqueeze(0)

# ---------------- LOAD MODELS ----------------

print("Loading models...")

models = []

for fold in range(NUM_FOLDS):

    model_path = os.path.join(
        MODEL_DIR,
        f"b3_ord_fold{fold}.pt"
    )

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=1
    )

    state = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    models.append(model)

thresholds = np.load(THRESHOLD_PATH)
thresholds = np.sort(thresholds)

print("All five models loaded successfully.")

# ---------------- PREDICTION ----------------

def predict_image(image_path):

    x = preprocess_image(image_path).to(DEVICE)

    fold_scores = []

    with torch.no_grad():

        for model in models:

            original_score = model(x).squeeze(-1)

            flipped_score = model(
                x.flip(3)
            ).squeeze(-1)

            score = 0.5 * (
                original_score + flipped_score
            )

            fold_scores.append(score.item())

    final_score = float(np.mean(fold_scores))

    predicted_grade = int(
        np.digitize(final_score, thresholds)
    )

    return predicted_grade, final_score

# ---------------- EVALUATION ----------------

print("\nReading test CSV...")

df = pd.read_csv(TEST_CSV)

required_columns = {"id_code", "diagnosis"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "CSV must contain id_code and diagnosis columns."
    )

actual_labels = []
predicted_labels = []
scores = []
image_ids = []
missing_images = []

print(f"Total test images: {len(df)}")

for index, row in df.iterrows():

    image_id = str(row["id_code"])
    actual_grade = int(row["diagnosis"])

    image_path = os.path.join(
        IMAGE_DIR,
        image_id + ".png"
    )

    if not os.path.exists(image_path):
        missing_images.append(image_id)
        continue

    try:
        predicted_grade, score = predict_image(image_path)

        image_ids.append(image_id)
        actual_labels.append(actual_grade)
        predicted_labels.append(predicted_grade)
        scores.append(score)

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(df)}")

    except Exception as error:
        print(f"Error with {image_id}: {error}")

# ---------------- METRICS ----------------

if len(actual_labels) == 0:
    raise RuntimeError("No images were successfully evaluated.")

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

precision = precision_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

recall = recall_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

print("\n========== TEST RESULTS ==========")

print(f"Evaluated images: {len(actual_labels)}")
print(f"Missing images: {len(missing_images)}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")

print("\nClassification Report:\n")

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)

# ---------------- SAVE RESULTS ----------------

results = pd.DataFrame({
    "id_code": image_ids,
    "actual_grade": actual_labels,
    "predicted_grade": predicted_labels,
    "ordinal_score": scores
})

results["correct"] = (
    results["actual_grade"] ==
    results["predicted_grade"]
)

results.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w"
) as file:
    file.write(report)

pd.DataFrame([{
    "evaluated_images": len(actual_labels),
    "missing_images": len(missing_images),
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": f1
}]).to_csv(
    os.path.join(OUTPUT_DIR, "metrics.csv"),
    index=False
)

if missing_images:
    pd.DataFrame({
        "missing_id_code": missing_images
    }).to_csv(
        os.path.join(OUTPUT_DIR, "missing_images.csv"),
        index=False
    )

print("\nEvaluation completed!")
print("Results saved in:", OUTPUT_DIR)
