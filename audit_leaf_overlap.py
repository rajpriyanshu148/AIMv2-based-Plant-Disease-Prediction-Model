
import csv
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path("dataset/PlantVillage")
CSV_FILE = ROOT / "leaf_metadata.csv"

groups = defaultdict(list)

with open(CSV_FILE, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        groups[row["leaf_id"]].append(row)

overlaps = {
    leaf_id: records
    for leaf_id, records in groups.items()
    if {r["split"] for r in records} == {"train", "test"}
}

print("=" * 65)
print("LEAF GROUP OVERLAP AUDIT")
print("=" * 65)

print("Overlapping groups:", len(overlaps))

match_types = Counter()
same_class = 0
different_class = 0

for leaf_id, records in overlaps.items():
    for row in records:
        match_types[row["match_type"]] += 1

    classes = {r["class_name"] for r in records}

    if len(classes) == 1:
        same_class += 1
    else:
        different_class += 1

print("\nMatch types among overlapping records:")
for name, count in match_types.items():
    print(name, ":", count)

print("\nOverlapping groups with same class:", same_class)
print("Overlapping groups with different classes:", different_class)

print("\nFirst 20 overlapping groups:")

for index, (leaf_id, records) in enumerate(overlaps.items()):
    if index == 20:
        break

    print("\nLeaf ID:", leaf_id)

    for row in records:
        print(
            row["split"],
            "|",
            row["class_name"],
            "|",
            row["match_type"],
            "|",
            row["image_path"]
        )

# Save complete audit for inspection
output = ROOT / "leaf_overlap_audit.csv"

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "leaf_id", "split", "class_name",
            "match_type", "image_path"
        ]
    )

    writer.writeheader()

    for leaf_id, records in overlaps.items():
        for row in records:
            writer.writerow({"leaf_id": leaf_id, **row})

print("\nFull audit saved to:", output.resolve())
