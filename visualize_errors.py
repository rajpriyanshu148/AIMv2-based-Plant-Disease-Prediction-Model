
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import math
import textwrap

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")

PREDICTIONS_FILE = ROOT / "results/test_predictions.csv"
TEST_SPLIT_FILE = ROOT / "test_split.csv"

IMAGE_ROOT = ROOT
OUTPUT_DIR = ROOT / "results/error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

predictions = pd.read_csv(PREDICTIONS_FILE)
test_split = pd.read_csv(TEST_SPLIT_FILE)

if len(predictions) != len(test_split):
    raise ValueError(
        f"Row count mismatch: predictions={len(predictions)}, "
        f"test_split={len(test_split)}"
    )

# The test predictions were generated from the test DataLoader,
# which uses test_split.csv with shuffle=False.
# Therefore, row order is preserved.
data = pd.concat(
    [
        test_split.reset_index(drop=True),
        predictions.reset_index(drop=True)
    ],
    axis=1
)

# Verify row-wise class alignment before selecting errors.
if not (data["class_name"] == data["true_class"]).all():
    mismatches = data[
        data["class_name"] != data["true_class"]
    ]

    raise ValueError(
        "Class alignment failed. Do not generate the report. "
        f"Mismatch count: {len(mismatches)}"
    )

# --------------------------------------------------
# 3. SELECT INCORRECT PREDICTIONS
# --------------------------------------------------

errors = data[data["correct"] == False].copy()

print("Total test images:", len(data))
print("Incorrect predictions:", len(errors))
print("Error rate:", round(len(errors) / len(data) * 100, 3), "%")

# Resolve image paths and verify files exist.
errors["resolved_path"] = errors["image_path"].apply(
    lambda p: IMAGE_ROOT / p
)

missing = errors[
    ~errors["resolved_path"].apply(lambda p: p.is_file())
]

if len(missing):
    raise FileNotFoundError(
        f"{len(missing)} misclassified image files could not be found. "
        f"First missing path: {missing.iloc[0]['resolved_path']}"
    )

# Save a detailed error table.
errors.to_csv(
    OUTPUT_DIR / "misclassified_images.csv",
    index=False
)

# --------------------------------------------------
# 4. IMAGE LABEL FORMATTING
# --------------------------------------------------

def shorten_label(label, width=29):
    label = str(label).replace("___", " / ")
    label = label.replace("_", " ")
    return textwrap.fill(label, width=width)


# --------------------------------------------------
# 5. GENERATE CONTACT SHEETS
# --------------------------------------------------

IMAGES_PER_SHEET = 20
COLUMNS = 4

THUMBNAIL_SIZE = (320, 250)

total_errors = len(errors)
total_sheets = math.ceil(total_errors / IMAGES_PER_SHEET)

for sheet_index in range(total_sheets):

    start = sheet_index * IMAGES_PER_SHEET
    end = min(start + IMAGES_PER_SHEET, total_errors)

    batch = errors.iloc[start:end]

    rows = math.ceil(len(batch) / COLUMNS)

    fig, axes = plt.subplots(
        rows,
        COLUMNS,
        figsize=(20, rows * 5.5),
        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for local_index, (_, record) in enumerate(batch.iterrows()):

        ax = axes[local_index]

        image_path = record["resolved_path"]

        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.thumbnail(THUMBNAIL_SIZE)
            display_image = ImageOps.pad(
                image,
                THUMBNAIL_SIZE,
                color="white"
            )

        ax.imshow(display_image)

        true_label = shorten_label(record["true_class"])
        predicted_label = shorten_label(record["predicted_class"])

        confidence = float(record["confidence"])

        ax.set_title(
            f"Actual: {true_label}\n"
            f"Predicted: {predicted_label}\n"
            f"Confidence: {confidence:.2%}",
            fontsize=8,
            pad=8
        )

        ax.axis("off")

    fig.suptitle(
        f"AIMv2-Large — Misclassified Test Images "
        f"({start + 1}–{end} of {total_errors})",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_file = (
        OUTPUT_DIR /
        f"error_contact_sheet_{sheet_index + 1:02d}.png"
    )

    plt.savefig(
        output_file,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_file)

# --------------------------------------------------
# 6. SAVE SUMMARY
# --------------------------------------------------

error_summary = (
    errors.groupby("true_class")
    .size()
    .sort_values(ascending=False)
    .rename("incorrect_predictions")
    .reset_index()
)

error_summary.to_csv(
    OUTPUT_DIR / "errors_by_actual_class.csv",
    index=False
)

print("\nVisual error analysis completed.")
print("Output directory:", OUTPUT_DIR.resolve())
print("Total contact sheets:", total_sheets)
print("Total images visualized:", total_errors)
