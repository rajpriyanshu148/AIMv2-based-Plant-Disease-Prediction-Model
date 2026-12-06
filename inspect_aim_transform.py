import inspect
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
from aim.v1.torch.data import val_transforms

ROOT = Path("dataset/PlantVillage")

print("Transform function signature:")
print(inspect.signature(val_transforms))

# Load one training image.
df = pd.read_csv(ROOT / "train_split.csv")
sample = df.iloc[0]

image_path = ROOT / sample["image_path"]

print("\nSample image:", image_path)
print("Class:", sample["class_name"])

image = Image.open(image_path).convert("RGB")

# Official AIM validation preprocessing.
transform = val_transforms(img_size=224)
tensor = transform(image)

print("\n========== TRANSFORM OUTPUT ==========")
print("Transform:", transform)
print("Tensor shape:", tensor.shape)
print("Tensor dtype:", tensor.dtype)
print("Minimum value:", tensor.min().item())
print("Maximum value:", tensor.max().item())
print("Finite values:", torch.isfinite(tensor).all().item())

assert tensor.shape == (3, 224, 224)
assert torch.isfinite(tensor).all()

print("\nPreprocessing inspection passed.")