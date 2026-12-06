"""Train a frozen-backbone ResNet-50 baseline on the existing PlantVillage split."""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from PIL import Image
from aim.v1.torch.data import val_transforms


ROOT = Path("dataset/PlantVillage")
RESULTS_DIR = ROOT / "results" / "resnet50_baseline"
SEED = 42
NUM_CLASSES = 38
BATCH_SIZE = 16
NUM_WORKERS = 0
EPOCHS = 50
PATIENCE = 7
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class PlantVillageSplit(Dataset):
    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int], transform):
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(ROOT / row["image_path"]) as source:
            image = source.convert("RGB")
        return self.transform(image), self.class_to_idx[row["class_name"]]


class FrozenResNet50(nn.Module):
    def __init__(self, num_classes: int, weights):
        super().__init__()
        network = resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(network.children())[:-1])
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.classifier = nn.Linear(network.fc.in_features, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen BatchNorm statistics fixed while fitting only the head.
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images).flatten(1)
        return self.classifier(features)


def evaluate(model, loader, device, criterion, num_classes):
    model.eval()
    targets, predictions = [], []
    loss_sum = 0.0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            loss_sum += loss.item() * labels.size(0)
            count += labels.size(0)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())
    return {
        "loss": loss_sum / count,
        "accuracy": accuracy_score(targets, predictions),
        "macro_precision": precision_score(targets, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, predictions, average="macro", zero_division=0),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
        "targets": targets,
        "predictions": predictions,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(ROOT / "train_split.csv")
    val_df = pd.read_csv(ROOT / "validation_split.csv")
    with (ROOT / "class_to_idx.json").open(encoding="utf-8") as stream:
        class_to_idx = json.load(stream)
    class_to_idx = {name: int(index) for name, index in class_to_idx.items()}
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    assert len(classes) == NUM_CLASSES, f"Expected {NUM_CLASSES} classes, got {len(classes)}"
    assert set(train_df["class_name"]) == set(classes)
    assert set(val_df["class_name"]) == set(classes)
    overlap = set(train_df["image_path"]) & set(val_df["image_path"])
    assert not overlap, f"Train/validation image overlap: {len(overlap)}"

    transform = val_transforms(img_size=224)
    train_dataset = PlantVillageSplit(train_df, class_to_idx, transform)
    val_dataset = PlantVillageSplit(val_df, class_to_idx, transform)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )

    weights = ResNet50_Weights.IMAGENET1K_V2
    model = FrozenResNet50(NUM_CLASSES, weights).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    config = {
        "architecture": "ResNet-50",
        "weights": weights.name,
        "num_classes": NUM_CLASSES,
        "class_to_idx": class_to_idx,
        "backbone_frozen": True,
        "training_csv": str(ROOT / "train_split.csv"),
        "validation_csv": str(ROOT / "validation_split.csv"),
        "test_set_used": False,
        "preprocessing": str(transform),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs_max": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "checkpoint_selection_metric": "validation_macro_f1",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "train_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
    }
    if device.type == "cuda":
        config["gpu"] = torch.cuda.get_device_name(0)
        config["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3)
    (RESULTS_DIR / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Device: {device}", flush=True)
    print(f"Train samples: {len(train_dataset)}; validation samples: {len(val_dataset)}; classes: {len(classes)}", flush=True)
    print(f"Pretrained weights: {weights.name}; batch size: {BATCH_SIZE}; validation-only checkpoint selection", flush=True)

    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        val = evaluate(model, val_loader, device, criterion, NUM_CLASSES)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_precision": val["macro_precision"],
            "val_macro_recall": val["macro_recall"],
            "val_macro_f1": val["macro_f1"],
            "val_weighted_f1": val["weighted_f1"],
            "learning_rate": LEARNING_RATE,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train loss {record['train_loss']:.4f} | "
            f"val acc {record['val_accuracy']:.4f} | val macro F1 {record['val_macro_f1']:.4f} | "
            f"{time.time() - start_time:.1f}s elapsed",
            flush=True,
        )
        (RESULTS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val["macro_f1"] > best_macro_f1:
            best_macro_f1 = val["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "ResNet-50",
                "weights": weights.name,
                "num_classes": NUM_CLASSES,
                "class_to_idx": class_to_idx,
                "backbone_frozen": True,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "config": config,
            }, RESULTS_DIR / "resnet50_best.pt")
            print("  Saved new best validation checkpoint.", flush=True)
        else:
            stale_epochs += 1
        if stale_epochs >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without validation macro-F1 improvement.", flush=True)
            break

    checkpoint = torch.load(RESULTS_DIR / "resnet50_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    best = evaluate(model, val_loader, device, criterion, NUM_CLASSES)
    metrics = {key: best[key] for key in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")}
    metrics.update({"best_epoch": best_epoch, "epochs_completed": len(history), "selection_metric": "validation_macro_f1"})
    (RESULTS_DIR / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = classification_report(
        best["targets"], best["predictions"], labels=list(range(NUM_CLASSES)),
        target_names=classes, output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(RESULTS_DIR / "classification_report.csv", index_label="class")
    matrix = confusion_matrix(best["targets"], best["predictions"], labels=list(range(NUM_CLASSES)))
    pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual_class").to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )
    with (RESULTS_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print("\nBest validation metrics:", json.dumps(metrics, indent=2), flush=True)
    print(f"Results: {RESULTS_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
