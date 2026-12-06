
from pathlib import Path
from collections import Counter
from PIL import Image
import csv

ROOT = Path("dataset/PlantVillage")
SPLIT_DIR = ROOT / "splits"

def read_manifest(filename):
    path = SPLIT_DIR / filename
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

train_paths = read_manifest("color_train.txt")
test_paths = read_manifest("color_test.txt")

print("=" * 65)
print("PLANTVILLAGE DATASET VERIFICATION")
print("=" * 65)

# 1. Basic counts
print("\n1. MANIFEST COUNTS")
print("Training images:", len(train_paths))
print("Testing images:", len(test_paths))
print("Total:", len(train_paths) + len(test_paths))

# 2. Duplicate checks
print("\n2. DUPLICATE CHECKS")

print("Training duplicate entries:",
      len(train_paths) - len(set(train_paths)))

print("Testing duplicate entries:",
      len(test_paths) - len(set(test_paths)))

overlap = set(train_paths) & set(test_paths)
print("Train-test overlapping paths:", len(overlap))

# 3. Verify image existence
print("\n3. IMAGE EXISTENCE CHECK")

all_paths = train_paths + test_paths

missing = [
    p for p in all_paths
    if not (ROOT / Path(p)).is_file()
]

print("Expected images:", len(all_paths))
print("Missing images:", len(missing))

if missing:
    print("First missing paths:")
    for path in missing[:10]:
        print(path)

# 4. Class distribution
print("\n4. CLASS DISTRIBUTION")

class_counts = Counter()

for path in train_paths:
    class_name = Path(path).parent.name
    class_counts[class_name] += 1

for path in test_paths:
    class_name = Path(path).parent.name
    class_counts[class_name] += 1

print("Number of classes:", len(class_counts))

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name}: {count}")

# 5. Save class distribution
output_file = ROOT / "class_distribution.csv"

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["class_name", "image_count"])

    for class_name, count in sorted(class_counts.items()):
        writer.writerow([class_name, count])

print("\nClass distribution saved:", output_file)

# 6. Image properties
print("\n5. IMAGE PROPERTY INSPECTION")

sample_paths = all_paths[:100]
dimensions = Counter()
modes = Counter()
corrupt = []

for relative_path in sample_paths:
    image_path = ROOT / Path(relative_path)

    try:
        with Image.open(image_path) as img:
            dimensions[img.size] += 1
            modes[img.mode] += 1
            img.verify()
    except Exception as error:
        corrupt.append((relative_path, str(error)))

print("Sample images inspected:", len(sample_paths))
print("Image dimensions:", dimensions)
print("Image modes:", modes)
print("Corrupt sample images:", len(corrupt))

# 7. Final status
print("\n6. FINAL STATUS")

valid = (
    len(train_paths) == len(set(train_paths))
    and len(test_paths) == len(set(test_paths))
    and len(overlap) == 0
    and len(missing) == 0
    and len(class_counts) == 38
    and len(corrupt) == 0
)

print("Dataset verification:", "PASSED" if valid else "CHECK REQUIRED")

print("\nVerification completed.")
