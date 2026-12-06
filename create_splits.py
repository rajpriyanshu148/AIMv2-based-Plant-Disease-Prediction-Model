
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("dataset/PlantVillage")

metadata = pd.read_csv(
    ROOT / "leaf_metadata_corrected.csv"
)

# Separate the official training and test records
official_train = metadata[metadata["split"] == "train"].copy()
official_test = metadata[metadata["split"] == "test"].copy()

# Only verified mapped groups participate in the
# group-aware validation split.
mapped_train = official_train[
    official_train["leaf_id"].notna()
    & (official_train["leaf_id"].astype(str).str.strip() != "")
].copy()

unmapped_train = official_train[
    official_train["leaf_id"].isna()
    | (official_train["leaf_id"].astype(str).str.strip() == "")
].copy()

print("Official training records:", len(official_train))
print("Mapped training records:", len(mapped_train))
print("Unmapped training records:", len(unmapped_train))
print("Official test records:", len(official_test))

# Create reproducible 80:20 group-aware split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, val_indices = next(
    splitter.split(
        mapped_train,
        y=mapped_train["class_name"],
        groups=mapped_train["leaf_id"]
    )
)

mapped_train_part = mapped_train.iloc[train_indices].copy()
validation = mapped_train.iloc[val_indices].copy()

# Unmapped training images stay in training only
training = pd.concat(
    [mapped_train_part, unmapped_train],
    ignore_index=True
)

# Check group separation
train_groups = set(training["leaf_id"].dropna()) - {""}
val_groups = set(validation["leaf_id"].dropna()) - {""}

overlap = train_groups & val_groups

# Class coverage
all_classes = set(metadata["class_name"])
train_classes = set(training["class_name"])
val_classes = set(validation["class_name"])
test_classes = set(official_test["class_name"])

print("\n========== SPLIT RESULTS ==========")
print("Training images:", len(training))
print("Validation images:", len(validation))
print("Official test images:", len(official_test))

print("\nTraining classes:", len(train_classes))
print("Validation classes:", len(val_classes))
print("Test classes:", len(test_classes))
print("Total classes:", len(all_classes))

print("\nVerified train-validation group overlap:", len(overlap))
print("Classes missing from training:", sorted(all_classes - train_classes))
print("Classes missing from validation:", sorted(all_classes - val_classes))
print("Classes missing from test:", sorted(all_classes - test_classes))

# Save splits
training.to_csv(ROOT / "train_split.csv", index=False)
validation.to_csv(ROOT / "validation_split.csv", index=False)
official_test.to_csv(ROOT / "test_split.csv", index=False)

print("\nSaved:")
print("train_split.csv")
print("validation_split.csv")
print("test_split.csv")

if overlap:
    raise RuntimeError("Leaf-group leakage detected!")

if train_classes != all_classes:
    raise RuntimeError("Some classes are missing from training!")

if val_classes != all_classes:
    raise RuntimeError(
        "Some classes are missing from validation. "
        "We need to adjust the fold before proceeding."
    )

if test_classes != all_classes:
    raise RuntimeError("Some classes are missing from test!")

print("\nSPLIT VERIFICATION PASSED")
