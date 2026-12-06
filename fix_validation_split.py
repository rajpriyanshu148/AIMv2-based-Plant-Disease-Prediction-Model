import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path("dataset/PlantVillage")

train_path = ROOT / "train_split.csv"
val_path = ROOT / "validation_split.csv"
test_path = ROOT / "test_split.csv"

train = pd.read_csv(train_path)
validation = pd.read_csv(val_path)
test = pd.read_csv(test_path)

# These are the eight classes with zero verified leaf-group mappings.
unmapped_only_classes = [
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___healthy",
    "Squash___Powdery_mildew",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
]

additional_validation = []
remaining_training = []

for class_name in unmapped_only_classes:
    class_rows = train[train["class_name"] == class_name]

    if len(class_rows) < 2:
        raise RuntimeError(
            f"Not enough training images for {class_name}"
        )

    class_train, class_val = train_test_split(
        class_rows,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    remaining_training.append(class_train)
    additional_validation.append(class_val)

    print(
        f"{class_name}: "
        f"training={len(class_train)}, "
        f"validation={len(class_val)}"
    )

# Keep all existing records except the eight classes being re-split.
other_training = train[
    ~train["class_name"].isin(unmapped_only_classes)
]

train_fixed = pd.concat(
    [other_training] + remaining_training,
    ignore_index=True
)

validation_fixed = pd.concat(
    [validation] + additional_validation,
    ignore_index=True
)

# Verify class coverage.
train_classes = set(train_fixed["class_name"])
val_classes = set(validation_fixed["class_name"])
test_classes = set(test["class_name"])

all_classes = set(train["class_name"]) | set(validation["class_name"])

print("\n========== FINAL SPLIT RESULTS ==========")
print("Training images:", len(train_fixed))
print("Validation images:", len(validation_fixed))
print("Test images:", len(test))

print("\nTraining classes:", len(train_classes))
print("Validation classes:", len(val_classes))
print("Test classes:", len(test_classes))

print("Missing training classes:", sorted(all_classes - train_classes))
print("Missing validation classes:", sorted(all_classes - val_classes))
print("Missing test classes:", sorted(all_classes - test_classes))

# Verify mapped leaf groups do not overlap.
def mapped_groups(df):
    valid = df[
        df["leaf_id"].notna()
        & (df["leaf_id"].astype(str).str.strip() != "")
    ]
    return set(valid["leaf_id"].astype(str))

train_groups = mapped_groups(train_fixed)
val_groups = mapped_groups(validation_fixed)

overlap = train_groups.intersection(val_groups)

print("\nVerified mapped train-validation group overlap:", len(overlap))

if overlap:
    raise RuntimeError("Verified leaf-group leakage detected!")

if train_classes != all_classes:
    raise RuntimeError("Some classes are missing from training!")

if val_classes != all_classes:
    raise RuntimeError("Some classes are missing from validation!")

if test_classes != all_classes:
    raise RuntimeError("Some classes are missing from test!")

# Save final files.
train_fixed.to_csv(train_path, index=False)
validation_fixed.to_csv(val_path, index=False)

print("\nFinal split files saved successfully.")