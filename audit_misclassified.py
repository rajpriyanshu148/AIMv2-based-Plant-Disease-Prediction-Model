
from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "error_analysis"

PREDICTIONS_FILE = RESULTS / "test_predictions.csv"
TEST_SPLIT_FILE = ROOT / "test_split.csv"

OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

predictions = pd.read_csv(PREDICTIONS_FILE)
test_split = pd.read_csv(TEST_SPLIT_FILE)

if len(predictions) != len(test_split):
    raise ValueError("Prediction and test split row counts differ.")

data = pd.concat(
    [
        test_split.reset_index(drop=True),
        predictions.reset_index(drop=True)
    ],
    axis=1
)

if not (data["class_name"] == data["true_class"]).all():
    raise ValueError("Actual class mismatch. Stopping audit.")

errors = data[data["correct"] == False].copy()

print("=" * 60)
print("MISCLASSIFIED IMAGE DATA-QUALITY AUDIT")
print("=" * 60)

print("Total test images:", len(data))
print("Misclassified images:", len(errors))

# --------------------------------------------------
# 3. IMAGE DIMENSION AND READABILITY AUDIT
# --------------------------------------------------

widths = []
heights = []
image_modes = []
image_valid = []
image_errors = []

for _, row in errors.iterrows():

    path = ROOT / row["image_path"]

    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            widths.append(img.width)
            heights.append(img.height)
            image_modes.append(img.mode)

        image_valid.append(True)
        image_errors.append("")

    except Exception as exc:
        widths.append(None)
        heights.append(None)
        image_modes.append(None)
        image_valid.append(False)
        image_errors.append(str(exc))

errors["image_width"] = widths
errors["image_height"] = heights
errors["image_mode"] = image_modes
errors["image_valid"] = image_valid
errors["image_error"] = image_errors

errors["image_pixels"] = (
    errors["image_width"] * errors["image_height"]
)

# --------------------------------------------------
# 4. LEAF-GROUP AUDIT
# --------------------------------------------------

errors["leaf_id_missing"] = (
    errors["leaf_id"].isna()
    | (errors["leaf_id"].astype(str).str.strip() == "")
)

print("\nLEAF METADATA")
print("-" * 60)

print("\nMatch type distribution:")
print(errors["match_type"].value_counts(dropna=False).to_string())

print("\nMissing leaf IDs:", errors["leaf_id_missing"].sum())

known_groups = errors[~errors["leaf_id_missing"]]

group_counts = (
    known_groups.groupby(["class_name", "leaf_id"])
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
)

repeated_groups = group_counts[group_counts["error_count"] > 1]

print("\nUnique known leaf groups among errors:",
      known_groups["leaf_id"].nunique())

print("Groups with multiple misclassified images:",
      len(repeated_groups))

# --------------------------------------------------
# 5. CONFIDENCE AUDIT
# --------------------------------------------------

errors["confidence"] = pd.to_numeric(
    errors["confidence"],
    errors="coerce"
)

print("\nPREDICTION CONFIDENCE")
print("-" * 60)

print(errors["confidence"].describe().to_string())

for threshold in [0.50, 0.70, 0.90, 0.95]:
    count = (errors["confidence"] >= threshold).sum()

    print(
        f"Incorrect predictions with confidence >= "
        f"{threshold:.0%}: {count}"
    )

# --------------------------------------------------
# 6. ERROR SUMMARY BY CLASS
# --------------------------------------------------

class_summary = (
    errors.groupby("true_class")
    .agg(
        error_count=("true_class", "size"),
        mean_confidence=("confidence", "mean"),
        high_confidence_errors=(
            "confidence",
            lambda x: (x >= 0.90).sum()
        )
    )
    .sort_values("error_count", ascending=False)
)

print("\nERRORS BY ACTUAL CLASS")
print("-" * 60)
print(class_summary.to_string())

# --------------------------------------------------
# 7. IMAGE QUALITY SUMMARY
# --------------------------------------------------

print("\nIMAGE QUALITY")
print("-" * 60)

print("Readable images:", errors["image_valid"].sum())
print("Unreadable images:", (~errors["image_valid"]).sum())

print("\nImage dimension distribution:")
print(
    errors.groupby(
        ["image_width", "image_height"],
        dropna=False
    ).size().sort_values(ascending=False).head(15).to_string()
)

print("\nImage mode distribution:")
print(errors["image_mode"].value_counts(dropna=False).to_string())

# --------------------------------------------------
# 8. SAVE REPORTS
# --------------------------------------------------

errors.to_csv(
    OUTPUT / "misclassified_image_audit.csv",
    index=False
)

class_summary.to_csv(
    OUTPUT / "error_class_summary.csv"
)

group_counts.to_csv(
    OUTPUT / "error_leaf_group_counts.csv",
    index=False
)

repeated_groups.to_csv(
    OUTPUT / "repeated_error_leaf_groups.csv",
    index=False
)

summary = {
    "test_images": len(data),
    "incorrect_predictions": len(errors),
    "unreadable_images": int((~errors["image_valid"]).sum()),
    "missing_leaf_ids": int(errors["leaf_id_missing"].sum()),
    "unique_known_error_leaf_groups": int(
        known_groups["leaf_id"].nunique()
    ),
    "repeated_error_leaf_groups": len(repeated_groups),
    "errors_confidence_ge_90_percent": int(
        (errors["confidence"] >= 0.90).sum()
    ),
    "errors_confidence_ge_95_percent": int(
        (errors["confidence"] >= 0.95).sum()
    )
}

pd.Series(summary).to_json(
    OUTPUT / "audit_summary.json",
    indent=4
)

print("\n" + "=" * 60)
print("AUDIT COMPLETED")
print("=" * 60)
print("Reports saved in:", OUTPUT.resolve())

for file in OUTPUT.glob("*.csv"):
    print("-", file.name)

print("- audit_summary.json")
