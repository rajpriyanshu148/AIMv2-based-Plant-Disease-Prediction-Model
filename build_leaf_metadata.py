
from pathlib import Path
from collections import Counter
import json
import csv

ROOT = Path("dataset/PlantVillage")

MAP_FILE = ROOT / "leaf_grouping" / "leaf-map.json"
OUTPUT_FILE = ROOT / "leaf_metadata.csv"

def read_manifest(filename):
    path = ROOT / "splits" / filename
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

with open(MAP_FILE, "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

def get_leaf_id(relative_path):
    parts = relative_path.split("/")

    class_name = parts[2]
    filename = parts[3]

    image_identifier = filename.replace("_final_masked", "")

    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]

    image_identifier = image_identifier.split("copy")[0]

    for extension in [".jpg", ".JPG", ".png", ".PNG"]:
        image_identifier = image_identifier.replace(extension, "")

    image_identifier = image_identifier.strip()
    lookup_key = image_identifier.lower().strip()

    if lookup_key in leaf_map:
        suggestions = leaf_map[lookup_key]

        if len(suggestions) == 1:
            return suggestions[0], "single_match"

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion, "class_matched_ambiguous"

        return f"fallback_{image_identifier}", "ambiguous_fallback"

    return f"fallback_{image_identifier}", "unmapped_fallback"


rows = []
stats = Counter()

for split_name, manifest_name in [
    ("train", "color_train.txt"),
    ("test", "color_test.txt")
]:
    paths = read_manifest(manifest_name)

    for relative_path in paths:
        leaf_id, match_type = get_leaf_id(relative_path)

        class_name = relative_path.split("/")[2]

        rows.append({
            "image_path": relative_path,
            "class_name": class_name,
            "split": split_name,
            "leaf_id": leaf_id,
            "match_type": match_type
        })

        stats[match_type] += 1

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_path",
            "class_name",
            "split",
            "leaf_id",
            "match_type"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

# Check official train/test leaf group overlap
train_groups = {
    row["leaf_id"] for row in rows
    if row["split"] == "train"
}

test_groups = {
    row["leaf_id"] for row in rows
    if row["split"] == "test"
}

overlap = train_groups & test_groups

print("=" * 60)
print("LEAF METADATA GENERATION")
print("=" * 60)

print("Total records:", len(rows))

for match_type, count in stats.items():
    print(f"{match_type}: {count}")

print("\nUnique training leaf groups:", len(train_groups))
print("Unique testing leaf groups:", len(test_groups))
print("Train-test leaf group overlap:", len(overlap))

print("\nCSV saved to:", OUTPUT_FILE.resolve())
