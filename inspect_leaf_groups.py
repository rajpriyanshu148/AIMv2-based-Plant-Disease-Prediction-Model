
from pathlib import Path
from collections import Counter
import json

ROOT = Path("dataset/PlantVillage")

leaf_map_path = ROOT / "leaf_grouping" / "leaf-map.json"

with open(leaf_map_path, "r", encoding="utf-8") as file:
    leaf_map = json.load(file)

print("=" * 55)
print("LEAF GROUP METADATA INSPECTION")
print("=" * 55)

print("Mapping entries:", len(leaf_map))

print("\nFirst 5 mapping entries:")

for index, (key, value) in enumerate(leaf_map.items()):
    if index == 5:
        break

    print("Image identifier:", key)
    print("Leaf group candidates:", value)
    print("-" * 40)

candidate_counts = Counter(
    len(value) for value in leaf_map.values()
)

print("\nNumber of candidates per mapping entry:")
for count, frequency in sorted(candidate_counts.items()):
    print(f"{count} candidate(s): {frequency} entries")

print("\nMetadata inspection completed.")
