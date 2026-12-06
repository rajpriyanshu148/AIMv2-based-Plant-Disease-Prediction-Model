
from pathlib import Path
from collections import Counter
import json
import csv

ROOT = Path("dataset/PlantVillage")

MAP_FILE = ROOT / "leaf_grouping" / "leaf-map.json"
OUTPUT_FILE = ROOT / "leaf_metadata_corrected.csv"

with open(MAP_FILE, "r", encoding="utf-8") as f:
    leaf_map = json.load(f)


def read_manifest(filename):
    path = ROOT / "splits" / filename

    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def get_leaf_id(relative_path):
    parts = relative_path.split("/")

    class_name = parts[2]
    filename = parts[3]

    image_identifier = filename.replace("_final_masked", "")

    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]

    image_identifier = image_identifier.split("copy")[0]

    for ext in [".jpg", ".JPG", ".png", ".PNG"]:
        image_identifier = image_identifier.replace(ext, "")

    lookup_key = image_identifier.strip().lower()

    if lookup_key not in leaf_map:
        return None, "unmapped"

    suggestions = leaf_map[lookup_key]

    if len(suggestions) == 1:
        return suggestions[0], "single_match"

    matching = [
        item for item in suggestions
        if class_name in item
    ]

    if len(matching) == 1:
        return matching[0], "class_matched_ambiguous"

    return None, "unresolved_ambiguous"


rows = []
stats = Counter()

for split, manifest in [
    ("train", "color_train.txt"),
    ("test", "color_test.txt")
]:

    for image_path in read_manifest(manifest):

        leaf_id, match_type = get_leaf_id(image_path)

        rows.append({
            "image_path": image_path,
            "class_name": image_path.split("/")[2],
            "split": split,
            "leaf_id": leaf_id or "",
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


# Compare only verified metadata groups
train_groups = {
    row["leaf_id"] for row in rows
    if row["split"] == "train" and row["leaf_id"]
}

test_groups = {
    row["leaf_id"] for row in rows
    if row["split"] == "test" and row["leaf_id"]
}

overlap = train_groups & test_groups

print("=" * 60)
print("CORRECTED LEAF METADATA")
print("=" * 60)

print("Total records:", len(rows))

for name, count in stats.items():
    print(f"{name}: {count}")

print("\nVerified training groups:", len(train_groups))
print("Verified testing groups:", len(test_groups))
print("Verified train-test group overlap:", len(overlap))

print("\nSaved:", OUTPUT_FILE.resolve())
