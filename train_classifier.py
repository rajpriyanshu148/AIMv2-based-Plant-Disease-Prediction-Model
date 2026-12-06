import json
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")
FEATURE_DIR = ROOT / "features"
OUTPUT_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 512
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)

# --------------------------------------------------
# Load extracted features
# --------------------------------------------------

train_data = torch.load(
    FEATURE_DIR / "train_features.pt",
    map_location="cpu",
    weights_only=False
)

val_data = torch.load(
    FEATURE_DIR / "validation_features.pt",
    map_location="cpu",
    weights_only=False
)

X_train = train_data["features"].float()
y_train = train_data["labels"].long()

X_val = val_data["features"].float()
y_val = val_data["labels"].long()

with open(ROOT / "class_to_idx.json", "r", encoding="utf-8") as f:
    class_to_idx = json.load(f)

idx_to_class = {
    int(index): name
    for name, index in class_to_idx.items()
}

NUM_CLASSES = len(class_to_idx)
FEATURE_DIM = X_train.shape[1]

assert NUM_CLASSES == 38
assert FEATURE_DIM == 1024
assert X_train.shape[0] == y_train.shape[0]
assert X_val.shape[0] == y_val.shape[0]
assert torch.isfinite(X_train).all()
assert torch.isfinite(X_val).all()

print("\n========== DATASET ==========")
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Feature dimension:", FEATURE_DIM)
print("Number of classes:", NUM_CLASSES)

# Check class coverage.
print("Training classes:", len(torch.unique(y_train)))
print("Validation classes:", len(torch.unique(y_val)))

assert len(torch.unique(y_train)) == NUM_CLASSES
assert len(torch.unique(y_val)) == NUM_CLASSES

# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1024,
    shuffle=False
)

# --------------------------------------------------
# Linear classification head
# --------------------------------------------------

class LinearClassifier(nn.Module):

    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.classifier(x)


model = LinearClassifier(
    input_dim=FEATURE_DIM,
    num_classes=NUM_CLASSES
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.inference_mode():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(features)
            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    accuracy = accuracy_score(all_targets, all_predictions)

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    macro_precision = precision_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "predictions": all_predictions,
        "targets": all_targets,
    }


# --------------------------------------------------
# Training
# --------------------------------------------------

best_macro_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []

print("\n========== TRAINING STARTED ==========")

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    train_loss = total_loss / total_samples

    metrics = evaluate(model, val_loader)

    scheduler.step(metrics["macro_f1"])

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Accuracy: {metrics['accuracy']:.4f} | "
        f"Val Macro F1: {metrics['macro_f1']:.4f} | "
        f"Val Weighted F1: {metrics['weighted_f1']:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_weighted_f1": metrics["weighted_f1"],
        "val_macro_precision": metrics["macro_precision"],
        "val_macro_recall": metrics["macro_recall"],
        "learning_rate": current_lr,
    })

    if metrics["macro_f1"] > best_macro_f1:

        best_macro_f1 = metrics["macro_f1"]
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "feature_dim": FEATURE_DIM,
                "num_classes": NUM_CLASSES,
                "class_to_idx": class_to_idx,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
            },
            OUTPUT_DIR / "aimv2_linear_best.pt"
        )

        print("  Best model checkpoint saved.")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# --------------------------------------------------
# Final validation report using best checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    OUTPUT_DIR / "aimv2_linear_best.pt",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

best_metrics = evaluate(model, val_loader)

print("\n========== BEST VALIDATION RESULTS ==========")
print("Best epoch:", checkpoint["best_epoch"])
print(f"Accuracy: {best_metrics['accuracy']:.4f}")
print(f"Macro Precision: {best_metrics['macro_precision']:.4f}")
print(f"Macro Recall: {best_metrics['macro_recall']:.4f}")
print(f"Macro F1: {best_metrics['macro_f1']:.4f}")
print(f"Weighted F1: {best_metrics['weighted_f1']:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        best_metrics["targets"],
        best_metrics["predictions"],
        labels=list(range(NUM_CLASSES)),
        target_names=[
            idx_to_class[i] for i in range(NUM_CLASSES)
        ],
        zero_division=0
    )
)

with open(OUTPUT_DIR / "training_history.json", "w") as f:
    json.dump(history, f, indent=4)

with open(OUTPUT_DIR / "validation_metrics.json", "w") as f:
    json.dump({
        "best_epoch": checkpoint["best_epoch"],
        "accuracy": best_metrics["accuracy"],
        "macro_precision": best_metrics["macro_precision"],
        "macro_recall": best_metrics["macro_recall"],
        "macro_f1": best_metrics["macro_f1"],
        "weighted_f1": best_metrics["weighted_f1"],
    }, f, indent=4)

print("\nTraining completed.")
print("Best checkpoint:", OUTPUT_DIR / "aimv2_linear_best.pt")