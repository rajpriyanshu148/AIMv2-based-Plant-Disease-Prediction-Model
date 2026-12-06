"""Fine-tune ResNet-50 layer4 and the classifier from the frozen-head baseline."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from aim.v1.torch.data import val_transforms

from train_resnet50 import PlantVillageSplit


ROOT = Path("dataset/PlantVillage")
BASELINE_CHECKPOINT = ROOT / "results" / "resnet50_baseline" / "resnet50_best.pt"
RESULTS_DIR = ROOT / "results" / "resnet50_layer4_finetune"
SEED = 42
NUM_CLASSES = 38
BATCH_SIZE = 16
NUM_WORKERS = 0
EPOCHS = 15
PATIENCE = 5
LAYER4_LEARNING_RATE = 1e-5
CLASSIFIER_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class Layer4FineTune(nn.Module):
    def __init__(self, baseline_state):
        super().__init__()
        network = resnet50(weights=None)
        self.backbone = nn.Sequential(*list(network.children())[:-1])
        self.classifier = nn.Linear(network.fc.in_features, NUM_CLASSES)
        self.load_state_dict(baseline_state, strict=True)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone[7].parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen stages and BatchNorm running statistics fixed.
        self.backbone.eval()
        self.classifier.train(mode)
        return self

    def forward(self, images):
        with torch.no_grad():
            features = images
            for layer in self.backbone[:7]:
                features = layer(features)
        features = self.backbone[7](features)
        features = self.backbone[8](features).flatten(1)
        return self.classifier(features)


def evaluate(model, loader, device, criterion):
    model.eval()
    targets, predictions = [], []
    total_loss = 0.0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            count += labels.size(0)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": total_loss / count,
        "accuracy": accuracy_score(targets, predictions),
        "macro_precision": precision_score(targets, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, predictions, average="macro", zero_division=0),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
        "targets": targets,
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-from-best", action="store_true",
        help="Continue saved history from its best checkpoint; optimizer state is reset.",
    )
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(ROOT / "train_split.csv")
    val_df = pd.read_csv(ROOT / "validation_split.csv")
    baseline = torch.load(BASELINE_CHECKPOINT, map_location="cpu", weights_only=False)
    class_to_idx = {name: int(index) for name, index in baseline["class_to_idx"].items()}
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    assert len(classes) == NUM_CLASSES
    assert set(train_df["class_name"]) == set(classes)
    assert set(val_df["class_name"]) == set(classes)
    assert not (set(train_df["image_path"]) & set(val_df["image_path"]))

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

    history_path = RESULTS_DIR / "training_history.json"
    best_checkpoint_path = RESULTS_DIR / "resnet50_layer4_best.pt"
    if args.resume_from_best:
        history = json.loads(history_path.read_text(encoding="utf-8"))
        resume_checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        initial_state = resume_checkpoint["model_state_dict"]
        start_epoch = len(history) + 1
        best_record = max(history, key=lambda row: row["val_macro_f1"])
        best_macro_f1 = best_record["val_macro_f1"]
        best_epoch = best_record["epoch"]
        stale_epochs = len(history) - best_epoch
    else:
        history = []
        initial_state = baseline["model_state_dict"]
        start_epoch = 1
        best_macro_f1 = -1.0
        best_epoch = 0
        stale_epochs = 0
    model = Layer4FineTune(initial_state).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone[7].parameters(), "lr": LAYER4_LEARNING_RATE},
            {"params": model.classifier.parameters(), "lr": CLASSIFIER_LEARNING_RATE},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {
        "architecture": "ResNet-50",
        "initial_checkpoint": str(BASELINE_CHECKPOINT),
        "num_classes": NUM_CLASSES,
        "class_to_idx": class_to_idx,
        "trainable_layers": ["layer4", "classifier"],
        "frozen_batch_norm_statistics": True,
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
        "layer4_learning_rate": LAYER4_LEARNING_RATE,
        "classifier_learning_rate": CLASSIFIER_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "resumed_from_best_checkpoint": args.resume_from_best,
        "optimizer_state_reset_on_resume": args.resume_from_best,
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
    print(f"Fine-tuning layer4 and classifier from epoch {baseline['best_epoch']} baseline checkpoint", flush=True)
    print(f"Train samples: {len(train_dataset)}; validation samples: {len(val_dataset)}", flush=True)

    start_time = time.time()
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0.0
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
            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        val = evaluate(model, val_loader, device, criterion)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_precision": val["macro_precision"],
            "val_macro_recall": val["macro_recall"],
            "val_macro_f1": val["macro_f1"],
            "val_weighted_f1": val["weighted_f1"],
            "layer4_learning_rate": LAYER4_LEARNING_RATE,
            "classifier_learning_rate": CLASSIFIER_LEARNING_RATE,
        }
        history.append(record)
        (RESULTS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train loss {record['train_loss']:.4f} | "
            f"val acc {record['val_accuracy']:.4f} | val macro F1 {record['val_macro_f1']:.4f} | "
            f"{time.time() - start_time:.1f}s elapsed",
            flush=True,
        )
        if val["macro_f1"] > best_macro_f1:
            best_macro_f1 = val["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "ResNet-50",
                "num_classes": NUM_CLASSES,
                "class_to_idx": class_to_idx,
                "trainable_layers": ["layer4", "classifier"],
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "config": config,
            }, best_checkpoint_path)
            print("  Saved new best validation checkpoint.", flush=True)
        else:
            stale_epochs += 1
        if stale_epochs >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without validation macro-F1 improvement.", flush=True)
            break

    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    best = evaluate(model, val_loader, device, criterion)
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
