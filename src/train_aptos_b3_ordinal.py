"""5-fold Ordinal Regression EfficientNet-B3 on APTOS 2019.

Uses the existing leakage-free dev/test splits in results/splits/,
reuses /kaggle/working/aptos_300.npy if present, saves OOF predictions,
fits QWK cut-off thresholds on OOF (never on test), and evaluates flip TTA
on test_split.csv.
"""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

MODEL_NAME = "tf_efficientnet_b3.ns_jft_in1k"
IMG_SIZE = 300
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


class FundusDataset(Dataset):
    def __init__(self, images: np.ndarray, targets: np.ndarray, transform=None):
        self.images = images
        self.targets = targets.astype(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        x = torch.from_numpy(img).permute(2, 0, 1).float()
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return x, y


def load_fundus(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > 7
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) and len(cols):
        img = img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_images(df: pd.DataFrame, img_dir: Path, cache_path: Path | None) -> np.ndarray:
    if cache_path and cache_path.exists():
        print(f"Loading cached images from {cache_path}...", flush=True)
        arr = np.load(cache_path)
        if len(arr) == len(df):
            return arr
    cv2.setNumThreads(1)
    paths = [img_dir / f"{i}.png" for i in df["id_code"]]
    print(f"Preprocessing {len(paths)} images...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        arr = np.stack(list(ex.map(load_fundus, paths)))
    if cache_path:
        np.save(cache_path, arr)
    return arr


def apply_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    t = np.sort(thresholds)
    return np.digitize(scores, t)


def fit_qwk_thresholds(oof_scores: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    init_t = np.array([0.5, 1.5, 2.5, 3.5])

    def obj(t):
        preds = apply_thresholds(oof_scores, t)
        return -cohen_kappa_score(y_true, preds, weights="quadratic")

    res = minimize(obj, init_t, method="Nelder-Mead", options={"maxiter": 800})
    return np.sort(res.x)


@torch.no_grad()
def predict_scores(models: list[nn.Module], images: np.ndarray, norm, device: str, batch_size: int = 32) -> np.ndarray:
    all_preds = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        x_list = [torch.from_numpy(norm(image=im)["image"]).permute(2, 0, 1) for im in batch]
        x = torch.stack(x_list).to(device).float()

        fold_scores = []
        for m in models:
            m.eval()
            s = 0.5 * (m(x).squeeze(-1) + m(x.flip(3)).squeeze(-1))
            fold_scores.append(s.cpu().numpy())
        all_preds.append(np.mean(fold_scores, axis=0))
    return np.concatenate(all_preds, axis=0)


def save_eval(prefix: str, y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path) -> None:
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    print(f"[{prefix}] Acc={acc:.4f} | MacroF1={mf1:.4f} | QWK={qwk:.4f}", flush=True)

    pd.DataFrame({"Metric": ["Accuracy", "Macro F1", "QWK"], "Value": [acc, mf1, qwk]}).to_csv(
        out_dir / f"{prefix}_metrics.csv", index=False
    )
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    pd.DataFrame(rep).transpose().to_csv(out_dir / f"{prefix}_report.csv")
    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(out_dir / f"{prefix}_confusion_matrix.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--splits-dir", default="results/splits")
    parser.add_argument("--cache", default="/kaggle/working/aptos_300.npy")
    parser.add_argument("--loss", choices=["smoothl1", "mse"], default="smoothl1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--model-dir", default="models/efficientnet_b3_ordinal")
    parser.add_argument("--results-dir", default="results/efficientnet_b3_ordinal")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | loss={args.loss}", flush=True)

    df = pd.read_csv(args.csv)
    images = load_images(df, Path(args.images), Path(args.cache) if args.cache else None)
    id_to_idx = {str(c): i for i, c in enumerate(df["id_code"])}

    splits_dir = Path(args.splits_dir)
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    test_ids = set(test_df["id_code"].astype(str))
    hashes = {str(c): hashlib.md5(images[i].tobytes()).hexdigest() for c, i in id_to_idx.items()}
    test_hashes = {hashes[i] for i in test_ids if i in hashes}

    dev_parts = [pd.read_csv(splits_dir / "train_split.csv"), pd.read_csv(splits_dir / "val_split.csv")]
    dev_df = pd.concat(dev_parts, ignore_index=True)
    dev_df["id_code"] = dev_df["id_code"].astype(str)
    dev_df["hash"] = dev_df["id_code"].map(hashes)
    dev_df = dev_df[~dev_df["id_code"].isin(test_ids) & ~dev_df["hash"].isin(test_hashes)]
    dev_df = dev_df.drop_duplicates(subset=["hash"]).reset_index(drop=True)

    dev_imgs = np.stack([images[id_to_idx[c]] for c in dev_df["id_code"]])
    dev_y = dev_df["diagnosis"].to_numpy()

    cfg = timm.get_pretrained_cfg(MODEL_NAME)
    norm = A.Normalize(mean=cfg.mean, std=cfg.std)
    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        norm,
    ])
    val_tf = A.Compose([norm])

    criterion = nn.SmoothL1Loss(beta=0.5) if args.loss == "smoothl1" else nn.MSELoss()

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_scores = np.zeros(len(dev_df), dtype=np.float32)
    models = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(dev_imgs, dev_y)):
        tr_ds = FundusDataset(dev_imgs[tr_idx], dev_y[tr_idx], train_tf)
        va_ds = FundusDataset(dev_imgs[va_idx], dev_y[va_idx], val_tf)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_loss = float("inf")
        ckpt_path = model_dir / f"b3_ord_fold{fold}.pt"

        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                pred = model(x).squeeze(-1)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            va_losses = []
            with torch.no_grad():
                for x, y in va_loader:
                    x, y = x.to(device), y.to(device)
                    va_losses.append(criterion(model(x).squeeze(-1), y).item())
            va_loss = float(np.mean(va_losses))
            if va_loss < best_loss:
                best_loss = va_loss
                torch.save(model.state_dict(), ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        models.append(model)
        oof_scores[va_idx] = predict_scores([model], dev_imgs[va_idx], norm, device)
        print(f"Fold {fold} best val {args.loss}: {best_loss:.4f}", flush=True)

    oof_df = dev_df[["id_code", "diagnosis"]].copy()
    oof_df["oof_score"] = oof_scores
    oof_df.to_csv(results_dir / "oof_predictions.csv", index=False)

    thresholds = fit_qwk_thresholds(oof_scores, dev_y)
    np.save(results_dir / "oof_thresholds.npy", thresholds)
    print("OOF-fitted thresholds:", np.round(thresholds, 4), flush=True)
    save_eval("oof_round", dev_y, np.clip(np.rint(oof_scores), 0, 4).astype(int), results_dir)
    save_eval("oof_thresh", dev_y, apply_thresholds(oof_scores, thresholds), results_dir)

    test_imgs = np.stack([images[id_to_idx[str(c)]] for c in test_df["id_code"]])
    test_y = test_df["diagnosis"].to_numpy()
    test_scores = predict_scores(models, test_imgs, norm, device)

    pred_df = test_df[["id_code", "diagnosis"]].copy()
    pred_df["score"] = test_scores
    pred_df["pred_round"] = np.clip(np.rint(test_scores), 0, 4).astype(int)
    pred_df["pred_thresh"] = apply_thresholds(test_scores, thresholds)
    pred_df.to_csv(results_dir / "ordinal_test_predictions.csv", index=False)

    save_eval("test_round", test_y, pred_df["pred_round"].to_numpy(), results_dir)
    save_eval("test_thresh", test_y, pred_df["pred_thresh"].to_numpy(), results_dir)


if __name__ == "__main__":
    main()
