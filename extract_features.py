import json
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from aim.v1.torch.data import val_transforms
from aim.v2.utils import load_pretrained

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path("dataset/PlantVillage")
OUTPUT_DIR = ROOT / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
NUM_WORKERS = 0

print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# Dataset
# --------------------------------------------------

class PlantVillageDataset(Dataset):

    def __init__(self, csv_file, class_to_idx, transform):
        self.data = pd.read_csv(csv_file)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = ROOT / row["image_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        label = self.class_to_idx[row["class_name"]]

        return image, label


# --------------------------------------------------
# Class mapping
# --------------------------------------------------

with open(ROOT / "class_to_idx.json", "r", encoding="utf-8") as f:
    class_to_idx = json.load(f)

print("Number of classes:", len(class_to_idx))

transform = val_transforms(img_size=224)

# --------------------------------------------------
# Load pretrained AIMv2
# --------------------------------------------------

print("\nLoading AIMv2-Large...")

model = load_pretrained(
    "aimv2-large-patch14-224",
    backend="torch"
)

model = model.to(DEVICE).half()
model.eval()

# Freeze all backbone parameters.
for parameter in model.parameters():
    parameter.requires_grad = False

print("AIMv2 loaded successfully.")
print("Backbone parameters frozen.")

# --------------------------------------------------
# Feature extraction
# --------------------------------------------------

def extract_split(split_name):

    csv_file = ROOT / f"{split_name}_split.csv"

    dataset = PlantVillageDataset(
        csv_file,
        class_to_idx,
        transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    all_features = []
    all_labels = []

    print(f"\nExtracting {split_name} features...")
    print("Images:", len(dataset))

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(loader):

            images = images.to(
                DEVICE,
                dtype=torch.float16,
                non_blocking=True
            )

            # AIMv2 output: [B, 256, 1024]
            tokens = model(images)

            # Global average pooling over token dimension.
            # Result: [B, 1024]
            features = tokens.mean(dim=1)

            if batch_index == 0:
                print("Token output shape:", tokens.shape)
                print("Pooled feature shape:", features.shape)
                print("Feature dtype:", features.dtype)

                assert features.shape[1] == 1024
                assert torch.isfinite(features).all()

            all_features.append(features.cpu())
            all_labels.append(labels)

            if (batch_index + 1) % 100 == 0:
                processed = min(
                    (batch_index + 1) * BATCH_SIZE,
                    len(dataset)
                )
                print(
                    f"Processed {processed}/{len(dataset)} images"
                )

            del images, tokens, features

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    output_file = OUTPUT_DIR / f"{split_name}_features.pt"

    torch.save(
        {
            "features": features,
            "labels": labels,
            "class_to_idx": class_to_idx,
            "backbone": "aimv2-large-patch14-224",
            "pooling": "mean over 256 output tokens",
        },
        output_file
    )

    print(f"\nSaved: {output_file}")
    print("Final feature shape:", features.shape)
    print("Final label shape:", labels.shape)

    return features.shape


# --------------------------------------------------
# Extract training and validation features
# --------------------------------------------------

if __name__ == "__main__":

    try:
        extract_split("train")
        extract_split("validation")

        print("\n========== EXTRACTION COMPLETED ==========")
        print("Training and validation features saved.")

    except torch.cuda.OutOfMemoryError:
        print("\nCUDA OUT OF MEMORY!")
        print("Reduce BATCH_SIZE to 1 and run again.")
        raise

    finally:
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()