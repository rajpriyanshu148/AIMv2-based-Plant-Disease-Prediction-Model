
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")

TEST_FEATURES = ROOT / "features/test_features.pt"
CHECKPOINT_PATH = ROOT / "models/aimv2_linear_best.pt"
OUTPUT_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Evaluation device:", DEVICE)

# --------------------------------------------------
# 2. LOAD TEST FEATURES
# --------------------------------------------------

print("\nLoading test features...")

test_data = torch.load(
    TEST_FEATURES,
    map_location="cpu",
    weights_only=False
)

X_test = test_data["features"].float()
y_test = test_data["labels"].long()

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)

# --------------------------------------------------
# 3. LOAD TRAINED CHECKPOINT
# --------------------------------------------------

print("\nLoading trained classifier...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

feature_dim = checkpoint["feature_dim"]
num_classes = checkpoint["num_classes"]
class_to_idx = checkpoint["class_to_idx"]

idx_to_class = {
    index: class_name
    for class_name, index in class_to_idx.items()
}

assert feature_dim == 1024
assert num_classes == 38
assert len(idx_to_class) == num_classes

# --------------------------------------------------
# 4. DEFINE CLASSIFIER
# --------------------------------------------------

class LinearClassifier(nn.Module):

    def __init__(self, feature_dim, num_classes):
        super().__init__()

        self.classifier = nn.Linear(
            feature_dim,
            num_classes
        )

    def forward(self, x):
        return self.classifier(x)


model = LinearClassifier(feature_dim, num_classes)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Checkpoint best epoch:", checkpoint["best_epoch"])
print(
    "Best validation macro F1:",
    checkpoint["best_validation_macro_f1"]
)

# --------------------------------------------------
# 5. GENERATE TEST PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

all_predictions = []
all_probabilities = []

batch_size = 512

with torch.inference_mode():

    for start in range(0, len(X_test), batch_size):

        end = start + batch_size

        batch_features = X_test[start:end].to(DEVICE)

        logits = model(batch_features)

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        if end % 2048 == 0 or end >= len(X_test):
            print(f"Evaluated {min(end, len(X_test))}/{len(X_test)}")

y_pred = np.array(all_predictions)
y_true = y_test.numpy()
y_prob = np.array(all_probabilities)

# --------------------------------------------------
# 6. CALCULATE METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision_macro, recall_macro, f1_macro, _ = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )
)

precision_weighted, recall_weighted, f1_weighted, _ = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )
)

print("\n" + "=" * 55)
print("OFFICIAL TEST SET RESULTS")
print("=" * 55)

print(f"Test samples       : {len(y_true)}")
print(f"Accuracy           : {accuracy:.4f}")
print(f"Macro Precision    : {precision_macro:.4f}")
print(f"Macro Recall       : {recall_macro:.4f}")
print(f"Macro F1-score     : {f1_macro:.4f}")
print(f"Weighted Precision : {precision_weighted:.4f}")
print(f"Weighted Recall    : {recall_weighted:.4f}")
print(f"Weighted F1-score  : {f1_weighted:.4f}")

# --------------------------------------------------
# 7. CLASSIFICATION REPORT
# --------------------------------------------------

class_names = [
    idx_to_class[i]
    for i in range(num_classes)
]

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(num_classes)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = OUTPUT_DIR / "test_classification_report.csv"

report_df.to_csv(report_path)

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(num_classes))
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")

plt.figure(figsize=(22, 19))

plt.imshow(cm, interpolation="nearest", aspect="auto")
plt.title("AIMv2-Large: PlantVillage Test Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(num_classes),
    range(num_classes),
    rotation=90
)

plt.yticks(
    range(num_classes),
    range(num_classes)
)

plt.colorbar()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. SAVE INDIVIDUAL PREDICTIONS
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "true_label": y_true,
    "predicted_label": y_pred,
    "true_class": [idx_to_class[i] for i in y_true],
    "predicted_class": [idx_to_class[i] for i in y_pred],
    "correct": y_true == y_pred,
    "confidence": y_prob.max(axis=1)
})

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE SUMMARY METRICS
# --------------------------------------------------

metrics = {
    "model": "AIMv2-Large",
    "backbone": "Frozen pretrained feature extractor",
    "classifier": "Linear classifier",
    "feature_dimension": feature_dim,
    "num_classes": num_classes,
    "test_samples": len(y_true),
    "best_checkpoint_epoch": checkpoint["best_epoch"],
    "best_validation_macro_f1": checkpoint[
        "best_validation_macro_f1"
    ],
    "test_accuracy": float(accuracy),
    "test_macro_precision": float(precision_macro),
    "test_macro_recall": float(recall_macro),
    "test_macro_f1": float(f1_macro),
    "test_weighted_precision": float(precision_weighted),
    "test_weighted_recall": float(recall_weighted),
    "test_weighted_f1": float(f1_weighted)
}

with open(OUTPUT_DIR / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --------------------------------------------------
# 11. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 55)
print("TEST EVALUATION COMPLETED")
print("=" * 55)

print("Saved results in:", OUTPUT_DIR.resolve())

print("\nGenerated files:")
print("- test_metrics.json")
print("- test_classification_report.csv")
print("- test_confusion_matrix.csv")
print("- test_confusion_matrix.png")
print("- test_predictions.csv")
