
from pathlib import Path
import requests
import zipfile
from tqdm import tqdm

ROOT = Path("dataset/PlantVillage")
RAW_DIR = ROOT / "raw"
SPLIT_DIR = ROOT / "splits"

RAW_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://huggingface.co/datasets/"
    "mohanty/PlantVillage/resolve/main"
)

ARCHIVE = ROOT / "data.zip"

def download_file(url, destination):
    if destination.exists():
        print(f"Already downloaded: {destination}")
        return

    print(f"\nDownloading: {destination.name}")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))

    with open(destination, "wb") as file:
        with tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=destination.name
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

# 1. Download original image archive
download_file(
    f"{BASE_URL}/data.zip",
    ARCHIVE
)

# 2. Download official split manifests
for split in ["color_train.txt", "color_test.txt"]:
    download_file(
        f"{BASE_URL}/splits/{split}",
        SPLIT_DIR / split
    )

# 3. Extract only RGB images
print("\nExtracting RGB images...")

with zipfile.ZipFile(ARCHIVE, "r") as archive:
    members = [
        name for name in archive.namelist()
        if name.startswith("raw/color/")
        and not name.endswith("/")
    ]

    print("RGB files found in archive:", len(members))

    for member in tqdm(members, desc="Extracting"):
        archive.extract(member, ROOT)

print("\nDataset download and extraction completed!")
print("Dataset location:", ROOT.resolve())
