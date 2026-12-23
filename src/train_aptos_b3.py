"""APTOS 2019 five-class grading: EfficientNet-B3, 5-fold ensemble, flip TTA.

Organized for Diabetic_Retinopathy_Project:
  - Uses results/splits/test_split.csv if available (for fair comparison with MobileNetV2)
  - Saves fold weights to models/efficientnet_b3/
  - Saves metrics, classification report, confusion matrix, and predictions to results/efficientnet_b3/

Example (Kaggle):
  python src/train_aptos_b3.py \
    --csv /kaggle/input/aptos2019-blindness-detection/train.csv \
    --images /kaggle/input/aptos2019-blindness-detection/train_images
"""

import argparse
import hashlib
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

# --- Configuration ---
MODEL_NAME = "tf_efficientnet_b3.ns_jft_in1k"
IMG_SIZE = 300
BATCH_SIZE = 16
EPOCHS = 20
FREEZE_EPOCHS = 2
NUM_FOLDS = 5
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fundus(path: Path) -> np.ndarray:
    """Read as RGB, crop the black border, and resize."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ys, xs = np.where(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 7)
    if len(ys):
        img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


class FundusDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: A.Compose):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.transform(image=self.images[idx])["image"]
        return torch.from_numpy(x).permute(2, 0, 1), int(self.labels[idx])


def get_transforms():
    cfg = timm.get_pretrained_cfg(MODEL_NAME)
    norm = A.Normalize(mean=cfg.mean, std=cfg.std)
    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-180, 180), p=0.8),
        A.RandomBrightnessContrast(0.15, 0.15, p=0.5),
        norm,
    ])
    eval_tf = A.Compose([norm])
    return train_tf, eval_tf


@torch.no_grad()
def predict_tta(model: torch.nn.Module, loader: DataLoader) -> np.ndarray:
    """Average softmax over the image and its horizontal flip."""
    model.eval()
    probs = []
    for x, _ in loader:
        x = x.to(DEVICE)
        p = (model(x).softmax(1) + model(x.flip(3)).softmax(1)) / 2
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


def prepare_splits(df: pd.DataFrame, images: np.ndarray, test_csv: Path):
    """Deduplicate dev data and align with existing test_split.csv if present."""
    df = df.copy()
    df["hash"] = [hashlib.md5(im.tobytes()).hexdigest() for im in images]

    if test_csv.exists():
        print(f"Using existing test split: {test_csv}")
        test_ids = set(pd.read_csv(test_csv)["id_code"].astype(str))
        is_test = df["id_code"].astype(str).isin(test_ids).to_numpy()
        test_hashes = set(df.loc[is_test, "hash"])

        # Keep test set intact; remove duplicates, label conflicts, and test-leaks from dev
        consistent = df.groupby("hash")["diagnosis"].transform("nunique") == 1
        not_dup = ~df.duplicated("hash")
        not_leaked = ~df["hash"].isin(test_hashes)
        is_dev = (~is_test) & consistent.to_numpy() & not_dup.to_numpy() & not_leaked.to_numpy()

        print(f"Dev images: {is_dev.sum()} | Test images: {is_test.sum()}")
        return np.where(is_dev)[0], np.where(is_test)[0]

    print("No existing test_split.csv found; creating a new stratified 15% test split.")
    consistent = df.groupby("hash")["diagnosis"].transform("nunique") == 1
    keep = (consistent & ~df.duplicated("hash")).to_numpy()
    print(f"Removed {(~keep).sum()} duplicate or conflicting images")
    valid_idx = np.where(keep)[0]
    dev_idx, test_idx = train_test_split(
        valid_idx,
        test_size=0.15,
        stratify=df.loc[valid_idx, "diagnosis"].to_numpy(),
        random_state=SEED,
    )
    return dev_idx, test_idx


def train_one_fold(
    fold: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_labels: np.ndarray,
    ckpt_path: Path,
) -> float:
    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=5,
        drop_rate=0.3,
        drop_path_rate=0.2,
    ).to(DEVICE)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-4},
            {"params": head_params, "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

    best_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        frozen = epoch < FREEZE_EPOCHS
        for p in backbone_params:
            p.requires_grad = not frozen
        if frozen:
            model.eval()
            model.get_classifier().train()

        for x, t in train_loader:
            x, t = x.to(DEVICE), t.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")):
                loss = loss_fn(model(x), t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        val_acc = (predict_tta(model, val_loader).argmax(1) == val_labels).mean()
        print(f"Fold {fold} | Epoch {epoch + 1:02d}/{EPOCHS} | val_acc: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = float(val_acc)
            torch.save(model.state_dict(), ckpt_path)

    return best_acc


def save_results(
    results_dir: Path,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    ensemble_probs: np.ndarray,
    val_scores: list[float],
) -> None:
    y_pred = ensemble_probs.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    print(f"\nCV Val Accuracy: {np.mean(val_scores):.4f} +/- {np.std(val_scores):.4f}")
    print(f"TEST Accuracy:   {acc:.4f}")
    print(f"TEST Macro F1:   {macro_f1:.4f}")
    print(f"TEST QWK:        {qwk:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))

    # 1. Metrics CSV (matches MobileNetV2 format)
    pd.DataFrame({
        "Metric": ["Accuracy", "Macro F1", "QWK", "CV Val Accuracy"],
        "Value": [acc, macro_f1, qwk, float(np.mean(val_scores))],
    }).to_csv(results_dir / "efficientnet_b3_metrics.csv", index=False)

    # 2. Classification Report CSV
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        results_dir / "efficientnet_b3_report.csv"
    )

    # 3. Confusion Matrix CSV
    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        results_dir / "efficientnet_b3_confusion_matrix.csv"
    )

    # 4. Test Predictions & Probabilities CSV
    pred_df = test_df[["id_code", "diagnosis"]].copy().reset_index(drop=True)
    pred_df["predicted"] = y_pred
    pred_df["confidence"] = ensemble_probs.max(axis=1)
    for i in range(5):
        pred_df[f"prob_{i}"] = ensemble_probs[:, i]
    pred_df.to_csv(results_dir / "efficientnet_b3_test_predictions.csv", index=False)

    print(f"All results saved to {results_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Train 5-fold EfficientNet-B3 on APTOS 2019")
    parser.add_argument("--csv", default="dataset/train.csv", help="Path to train.csv")
    parser.add_argument("--images", default="dataset/train_images", help="Path to train_images folder")
    parser.add_argument("--test-csv", default="results/splits/test_split.csv", help="Existing test split CSV")
    parser.add_argument("--model-dir", default="models/efficientnet_b3", help="Output folder for .pt weights")
    parser.add_argument("--results-dir", default="results/efficientnet_b3", help="Output folder for CSV results")
    args = parser.parse_args()

    seed_everything(SEED)
    print(f"Using device: {DEVICE}")

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    img_dir = Path(args.images)
    print(f"Loading and preprocessing {len(df)} fundus images...")
    images = np.stack([load_fundus(img_dir / f"{i}.png") for i in df["id_code"]])
    y = df["diagnosis"].to_numpy()

    dev_idx, test_idx = prepare_splits(df, images, Path(args.test_csv))
    train_tf, eval_tf = get_transforms()

    def make_loader(indices, tf, train=False):
        return DataLoader(
            FundusDataset(images[indices], y[indices], tf),
            batch_size=BATCH_SIZE,
            shuffle=train,
            drop_last=train,
            num_workers=2,
            pin_memory=(DEVICE == "cuda"),
        )

    test_loader = make_loader(test_idx, eval_tf, train=False)
    val_scores, test_probs = [], []

    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr_rel, va_rel) in enumerate(skf.split(dev_idx, y[dev_idx])):
        tr_idx, va_idx = dev_idx[tr_rel], dev_idx[va_rel]
        ckpt_path = model_dir / f"b3_fold{fold}.pt"

        best_acc = train_one_fold(
            fold=fold,
            train_loader=make_loader(tr_idx, train_tf, train=True),
            val_loader=make_loader(va_idx, eval_tf, train=False),
            val_labels=y[va_idx],
            ckpt_path=ckpt_path,
        )
        val_scores.append(best_acc)

        # Load best fold checkpoint and run TTA on the held-out test set
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=5).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        test_probs.append(predict_tta(model, test_loader))

    ensemble_probs = np.mean(test_probs, axis=0)
    save_results(results_dir, df.iloc[test_idx], y[test_idx], ensemble_probs, val_scores)


if __name__ == "__main__":
    main()
