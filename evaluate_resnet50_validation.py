"""Deterministically regenerate validation predictions and reports for the chosen checkpoint."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from aim.v1.torch.data import val_transforms

from train_resnet50 import PlantVillageSplit
from finetune_resnet50_layer4 import Layer4FineTune


ROOT = Path("dataset/PlantVillage")
RESULTS_DIR = ROOT / "results" / "resnet50_layer4_finetune"
CHECKPOINT_PATH = RESULTS_DIR / "resnet50_layer4_best.pt"
SEED = 42
BATCH_SIZE = 16


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    class_to_idx = {name: int(index) for name, index in checkpoint["class_to_idx"].items()}
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    classes = [idx_to_class[index] for index in range(len(idx_to_class))]
    validation_df = pd.read_csv(ROOT / "validation_split.csv")
    dataset = PlantVillageSplit(validation_df, class_to_idx, val_transforms(img_size=224))
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = Layer4FineTune(checkpoint["model_state_dict"]).to(device).eval()

    targets, predictions, confidences = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probabilities = logits.softmax(dim=1)
            confidence, predicted = probabilities.max(dim=1)
            targets.extend(labels.tolist())
            predictions.extend(predicted.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())

    actual_names = [idx_to_class[index] for index in targets]
    predicted_names = [idx_to_class[index] for index in predictions]
    prediction_df = pd.DataFrame({
        "image_path": validation_df["image_path"].tolist(),
        "actual_class": actual_names,
        "predicted_class": predicted_names,
        "correct": [actual == predicted for actual, predicted in zip(targets, predictions)],
        "confidence": confidences,
    })
    prediction_df.to_csv(RESULTS_DIR / "validation_predictions.csv", index=False)

    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "macro_precision": precision_score(targets, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, predictions, average="macro", zero_division=0),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
        "best_epoch": checkpoint["best_epoch"],
        "epochs_completed": len(json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8"))),
        "selection_metric": "validation_macro_f1",
        "training_selection_macro_f1": checkpoint["best_validation_macro_f1"],
        "evaluation": "deterministic float32 inference on validation_split.csv",
        "deterministic_algorithms": True,
        "test_set_used": False,
        "validation_samples": len(dataset),
        "device": str(device),
    }
    (RESULTS_DIR / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(RESULTS_DIR / "classification_report.csv", index_label="class")
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(classes))))
    pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual_class").to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    print(json.dumps(metrics, indent=2), flush=True)
    print("Prediction rows:", len(prediction_df), "correct:", int(prediction_df["correct"].sum()), flush=True)


if __name__ == "__main__":
    main()
