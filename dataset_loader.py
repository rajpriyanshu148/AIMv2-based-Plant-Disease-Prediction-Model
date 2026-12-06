import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from aim.v1.torch.data import val_transforms

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")
BATCH_SIZE = 4
NUM_WORKERS = 0  # Reliable starting point on Windows

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use the same deterministic preprocessing for all splits.
transform = val_transforms(img_size=224)

# --------------------------------------------------
# Dataset
# --------------------------------------------------

class PlantVillageDataset(Dataset):

    def __init__(self, csv_file, class_to_idx, transform=None):
        self.data = pd.read_csv(csv_file)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = ROOT / row["image_path"]
        class_name = row["class_name"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[class_name]

        return image, torch.tensor(label, dtype=torch.long)


# --------------------------------------------------
# Class mapping
# --------------------------------------------------

train_df = pd.read_csv(ROOT / "train_split.csv")

classes = sorted(train_df["class_name"].unique())

assert len(classes) == 38, (
    f"Expected 38 classes, found {len(classes)}"
)

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(classes)
}

idx_to_class = {
    index: class_name
    for class_name, index in class_to_idx.items()
}

# Save class mapping for reproducibility.
import json

with open(ROOT / "class_to_idx.json", "w", encoding="utf-8") as f:
    json.dump(class_to_idx, f, indent=4)


# --------------------------------------------------
# Create datasets
# --------------------------------------------------

train_dataset = PlantVillageDataset(
    ROOT / "train_split.csv",
    class_to_idx,
    transform
)

validation_dataset = PlantVillageDataset(
    ROOT / "validation_split.csv",
    class_to_idx,
    transform
)

test_dataset = PlantVillageDataset(
    ROOT / "test_split.csv",
    class_to_idx,
    transform
)


# --------------------------------------------------
# Create DataLoaders
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# --------------------------------------------------
# Verify one batch from each split
# --------------------------------------------------

print("Device:", DEVICE)
print("Number of classes:", len(classes))

for name, loader in [
    ("TRAIN", train_loader),
    ("VALIDATION", validation_loader),
    ("TEST", test_loader)
]:

    images, labels = next(iter(loader))

    print(f"\n========== {name} BATCH ==========")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)
    print("Image range:", images.min().item(), images.max().item())
    print("Labels:", labels.tolist())

    assert images.shape == (BATCH_SIZE, 3, 224, 224)
    assert labels.shape == (BATCH_SIZE,)
    assert torch.isfinite(images).all()

print("\nAll DataLoaders passed verification.")