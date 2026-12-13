import io
import random
import shutil
from pathlib import Path
import kagglehub
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_NAME = "microsoft/swin-tiny-patch4-window7-224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RandomJPEGCompression:
    def __init__(self, quality_min: int = 55, quality_max: int = 95, p: float = 0.5):
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        quality = random.randint(self.quality_min, self.quality_max)
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def prepare_dataset(max_per_class: int = 2500):
    if (DATA_DIR / "train").exists() and (DATA_DIR / "test").exists():
        print("Using existing prepared dataset in ./dataset")
        return

    raw_path = Path(kagglehub.dataset_download("manjilkarki/deepfake-and-real-images"))
    print("Downloaded Kaggle dataset to:", raw_path)

    fake_imgs = list(raw_path.rglob("*Fake*/*.jpg")) + list(raw_path.rglob("*fake*/*.jpg"))
    real_imgs = list(raw_path.rglob("*Real*/*.jpg")) + list(raw_path.rglob("*real*/*.jpg"))

    random.seed(42)
    fake_imgs = random.sample(fake_imgs, min(len(fake_imgs), max_per_class))
    real_imgs = random.sample(real_imgs, min(len(real_imgs), max_per_class))

    all_files = fake_imgs + real_imgs
    all_labels = ["FAKE"] * len(fake_imgs) + ["REAL"] * len(real_imgs)

    X_train, X_temp, y_train, y_temp = train_test_split(
        all_files, all_labels, test_size=0.30, stratify=all_labels, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    splits = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
    for split_name, (files, labels) in splits.items():
        for src, lbl in zip(files, labels):
            dst_dir = DATA_DIR / split_name / lbl
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / f"{src.parent.name}_{src.name}")

    print(f"Prepared balanced dataset: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test")


def main():
    print(f"Running on device: {DEVICE}")
    prepare_dataset(max_per_class=2500)

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    train_tf = transforms.Compose([
        RandomJPEGCompression(55, 95, p=0.5),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

    id2label = {v: k for k, v in train_ds.class_to_idx.items()}
    label2id = train_ds.class_to_idx

    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = 0.0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(5):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(pixel_values=imgs).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                preds = model(pixel_values=imgs).logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(f"Epoch {epoch + 1}/5 | Train Loss: {total_loss / len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(MODEL_DIR)
            processor.save_pretrained(MODEL_DIR)

    best_model = AutoModelForImageClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    best_model.eval()

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            probs = torch.softmax(best_model(pixel_values=imgs).logits, dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(probs.argmax(dim=1).cpu().numpy())
            y_prob.extend(probs[:, 1].cpu().numpy())

    print("\n=== Test Set Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=[id2label[0], id2label[1]]))
    print(f"Test ROC-AUC Score: {roc_auc_score(y_true, y_prob):.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=[id2label[0], id2label[1]], yticklabels=[id2label[0], id2label[1]])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Deepfake Detector — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()