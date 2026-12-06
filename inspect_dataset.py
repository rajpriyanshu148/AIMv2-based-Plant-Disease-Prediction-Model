
from pathlib import Path
import zipfile

ROOT = Path("dataset/PlantVillage")
RAW = ROOT / "raw"
SPLITS = ROOT / "splits"

print("=" * 60)
print("PLANTVILLAGE DATASET INSPECTION")
print("=" * 60)

# 1. Inspect directory structure
print("\nTop-level directories:")

for path in ROOT.iterdir():
    print(path.name, "(Directory)" if path.is_dir() else "(File)")

# 2. Count extracted images
images = list(RAW.rglob("*.jpg")) + list(RAW.rglob("*.JPG"))

print("\nExtracted JPG images:", len(images))

# 3. Inspect directory names
print("\nFirst 20 image paths:")

for path in images[:20]:
    print(path.relative_to(ROOT))

# 4. Inspect official split manifests
for filename in ["color_train.txt", "color_test.txt"]:
    path = SPLITS / filename

    print("\n" + "=" * 60)
    print("Manifest:", filename)

    if not path.exists():
        print("ERROR: Manifest not found")
        continue

    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print("Total entries:", len(lines))
    print("First 10 entries:")

    for line in lines[:10]:
        print(repr(line))

print("\nInspection completed.")
