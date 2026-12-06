import pandas as pd
from pathlib import Path

ROOT = Path("dataset/PlantVillage")
df = pd.read_csv(ROOT / "leaf_metadata_corrected.csv")

train = df[df["split"] == "train"].copy()

# A record is mapped only when it has a non-empty leaf ID.
train["is_mapped"] = (
    train["leaf_id"].notna()
    & (train["leaf_id"].astype(str).str.strip() != "")
)

summary = (
    train.groupby("class_name")
    .agg(
        total_images=("image_path", "count"),
        mapped_images=("is_mapped", "sum"),
    )
)

summary["unmapped_images"] = (
    summary["total_images"] - summary["mapped_images"]
)

summary["verified_leaf_groups"] = (
    train[train["is_mapped"]]
    .groupby("class_name")["leaf_id"]
    .nunique()
)

summary = summary.fillna(0).astype(int)

print("\n========== CLASS-WISE MAPPING DIAGNOSTIC ==========")
print(summary.to_string())

print("\nClasses with zero mapped images:")
print(summary[summary["mapped_images"] == 0].index.tolist())

print("\nClasses with fewer than 2 verified leaf groups:")
print(summary[summary["verified_leaf_groups"] < 2].index.tolist())