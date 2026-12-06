import torch
import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from aim.v1.torch.data import val_transforms
from aim.v2.utils import load_pretrained

ROOT = Path("dataset/PlantVillage")
FEATURE_DIR = ROOT / "features"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 2

class PlantVillageDataset(Dataset):
    def __init__(self, csv_file, class_to_idx, transform):
        self.data = pd.read_csv(csv_file)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(ROOT / row["image_path"]) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        label = self.class_to_idx[row["class_name"]]

        return image, label


train_data = torch.load(
    FEATURE_DIR / "train_features.pt",
    map_location="cpu",
    weights_only=False
)

class_to_idx = train_data["class_to_idx"]

dataset = PlantVillageDataset(
    ROOT / "test_split.csv",
    class_to_idx,
    val_transforms(img_size=224)
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Loading AIMv2-Large...")

model = load_pretrained(
    "aimv2-large-patch14-224",
    backend="torch"
).to(DEVICE).half()

model.eval()

for parameter in model.parameters():
    parameter.requires_grad = False

all_features = []
all_labels = []

with torch.inference_mode():
    for i, (images, labels) in enumerate(loader):

        images = images.to(
            DEVICE,
            dtype=torch.float16,
            non_blocking=True
        )

        tokens = model(images)
        features = tokens.mean(dim=1)

        all_features.append(features.cpu())
        all_labels.append(labels)

        if (i + 1) % 100 == 0:
            print(f"Processed {(i + 1) * BATCH_SIZE}/{len(dataset)}")

features = torch.cat(all_features)
labels = torch.cat(all_labels)

torch.save(
    {
        "features": features,
        "labels": labels,
        "class_to_idx": class_to_idx,
        "backbone": "aimv2-large-patch14-224",
        "pooling": "mean over 256 output tokens"
    },
    FEATURE_DIR / "test_features.pt"
)

print("\nTest feature extraction completed.")
print("Features:", features.shape)
print("Labels:", labels.shape)