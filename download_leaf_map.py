
from pathlib import Path
import requests

ROOT = Path("dataset/PlantVillage")
DEST = ROOT / "leaf_grouping" / "leaf-map.json"

DEST.parent.mkdir(parents=True, exist_ok=True)

URL = (
    "https://huggingface.co/datasets/"
    "mohanty/PlantVillage/resolve/main/"
    "leaf_grouping/leaf-map.json"
)

if DEST.exists():
    print("Leaf map already exists:", DEST)
else:
    print("Downloading official leaf-group metadata...")

    response = requests.get(URL, timeout=120)
    response.raise_for_status()

    DEST.write_bytes(response.content)

    print("Download successful!")
    print("File size:", round(DEST.stat().st_size / (1024 * 1024), 2), "MB")
    print("Saved to:", DEST.resolve())
