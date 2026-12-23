
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "tf_efficientnet_b3.ns_jft_in1k"
IMG_SIZE = 300

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "efficientnet_b3_ordinal"
THRESHOLD_PATH = (
    BASE_DIR / "results" / "efficientnet_b3_ordinal" / "oof_thresholds.npy"
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

CLASS_DESCRIPTIONS = [
    "No diabetic retinopathy detected by the model.",
    "The model predicts mild diabetic retinopathy.",
    "The model predicts moderate diabetic retinopathy.",
    "The model predicts severe diabetic retinopathy.",
    "The model predicts proliferative diabetic retinopathy.",
]

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="centered",
)


# --------------------------------------------------
# IMAGE PREPROCESSING
# Same preprocessing as training
# --------------------------------------------------

def preprocess_image(rgb_image):

    img = np.asarray(rgb_image, dtype=np.uint8).copy()

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    mask = gray > 7

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]

    if len(rows) and len(cols):
        img = img[
            rows[0]:rows[-1] + 1,
            cols[0]:cols[-1] + 1
        ]

    img = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return img


# --------------------------------------------------
# LOAD FIVE TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = timm.get_pretrained_cfg(MODEL_NAME)

    norm = A.Normalize(
        mean=cfg.mean,
        std=cfg.std
    )

    models = []

    for fold in range(5):

        checkpoint = MODEL_DIR / f"b3_ord_fold{fold}.pt"

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing model checkpoint: {checkpoint}"
            )

        model = timm.create_model(
            MODEL_NAME,
            pretrained=False,
            num_classes=1
        )

        try:
            state_dict = torch.load(
                checkpoint,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            state_dict = torch.load(
                checkpoint,
                map_location=device
            )

        model.load_state_dict(state_dict)

        model.to(device)
        model.eval()

        models.append(model)

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Missing thresholds file: {THRESHOLD_PATH}"
        )

    thresholds = np.sort(np.load(THRESHOLD_PATH))

    if len(thresholds) != 4:
        raise ValueError(
            "Expected exactly four ordinal thresholds."
        )

    return models, norm, thresholds, device


# --------------------------------------------------
# PREDICTION
# Five-fold ensemble + horizontal flip TTA
# --------------------------------------------------

@torch.no_grad()
def predict_severity(rgb_image, models, norm, thresholds, device):

    processed = preprocess_image(rgb_image)

    normalized = norm(image=processed)["image"]

    x = torch.from_numpy(normalized)
    x = x.permute(2, 0, 1).unsqueeze(0).float()
    x = x.to(device)

    fold_scores = []

    for model in models:

        original_score = model(x).squeeze(-1)

        flipped_score = model(
            x.flip(3)
        ).squeeze(-1)

        score = 0.5 * (
            original_score + flipped_score
        )

        fold_scores.append(score.item())

    # Average predictions from all five models
    average_score = float(np.mean(fold_scores))

    # Convert ordinal score into grade 0–4
    predicted_grade = int(
        np.digitize(average_score, thresholds)
    )

    predicted_grade = int(
        np.clip(predicted_grade, 0, 4)
    )

    return predicted_grade, average_score, processed


# --------------------------------------------------
# USER INTERFACE
# --------------------------------------------------

st.title("👁️ Diabetic Retinopathy Detection")

st.write(
    "Upload a retinal fundus image to obtain an experimental "
    "diabetic retinopathy severity prediction."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")
        rgb_image = np.array(image)

        st.subheader("Uploaded Retinal Image")

        st.image(
            rgb_image,
            caption="Uploaded fundus image",
            use_container_width=True
        )

        if st.button(
            "Predict Severity",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Loading models and predicting severity..."
            ):

                models, norm, thresholds, device = load_models()

                grade, score, processed = predict_severity(
                    rgb_image,
                    models,
                    norm,
                    thresholds,
                    device
                )

            st.divider()

            st.subheader("Prediction Result")

            st.metric(
                label="Predicted DR Grade",
                value=f"Grade {grade}"
            )

            st.success(
                f"Predicted Severity: {CLASS_NAMES[grade]}"
            )

            st.write(CLASS_DESCRIPTIONS[grade])

            with st.expander("View prediction details"):

                st.write(
                    f"**Ordinal ensemble score:** {score:.4f}"
                )

                st.write(
                    "**Decision thresholds:**",
                    np.round(thresholds, 4).tolist()
                )

                st.write(
                    "**Models used:** 5 EfficientNet-B3 fold models"
                )

                st.write(
                    "**Test-time augmentation:** Original + "
                    "horizontal flip"
                )

                st.write(
                    "**Device:**", device
                )

                st.image(
                    processed,
                    caption="Preprocessed 300 × 300 image",
                    use_container_width=True
                )

            st.info(
                "The ordinal ensemble score is not a probability "
                "or a measure of clinical confidence."
            )

    except Exception as e:

        st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "Research and educational demonstration only. "
    "This model is not a clinically validated diagnostic system "
    "and must not be used to make medical decisions."
)
