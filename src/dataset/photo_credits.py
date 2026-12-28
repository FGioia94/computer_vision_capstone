"""Find author, licence and source page of the iNaturalist photos used in the dataset.

The dataset photos are the default photo of each taxon, so every file is looked up by its
scientific name. A photo is "verified" only if the image on iNaturalist is the same as the
local one; otherwise author and licence are left empty. Finished rows are kept, so the
script can be stopped and restarted.
"""
import csv
import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHOTOS_DIR = PROJECT_ROOT / "data/initial"
OUTPUT_PATH = PROJECT_ROOT / "report/photo_credits.csv"
API_URL = "https://api.inaturalist.org/v1/taxa"
FIELDS = [
    "file", "in_test_split", "status", "scientific_name", "common_name", "attribution",
    "license", "photo_page", "photo_id", "taxon_page", "image_difference",
]
SECONDS_BETWEEN_REQUESTS = 1.1  # iNaturalist asks for at most about 60 requests per minute
MAX_DIFFERENCE = 6.0  # mean absolute difference on 0-255 pixels, after resizing

session = requests.Session()
session.headers["User-Agent"] = "image-dataset-credits/1.0"


def get(url, params=None):
    for attempt in range(5):
        time.sleep(SECONDS_BETWEEN_REQUESTS)
        try:
            response = session.get(url, params=params, timeout=30)
        except requests.RequestException:
            response = None
        if response is not None and response.status_code == 200:
            return response
        if response is not None and response.status_code not in (429, 500, 502, 503, 504):
            response.raise_for_status()
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"No answer from {url}")


# Compare small versions of the images: resizing to 128x128 averages away the JPEG noise, so the same
# photo saved at two different sizes gives a difference close to 0.
def thumbnail(image):
    return np.asarray(image.convert("RGB").resize((128, 128), Image.BOX), dtype=np.float32)


def image_difference(local, local_size, photo):
    url = photo.get("medium_url") or (photo.get("url") or "").replace("square", "medium")
    if not url:
        return None
    try:
        with Image.open(BytesIO(get(url).content)) as remote:
            # A different aspect ratio means a different photo or crop
            if abs(remote.width / remote.height - local_size[0] / local_size[1]) > 0.02:
                return 255.0
            return float(np.abs(thumbnail(remote) - local).mean())
    except (OSError, requests.HTTPError):
        return None


def find_photo(path):
    """Return (taxon, photo, difference). The photo is None if no image matches."""
    iconic_name, scientific_name, _ = path.stem.split("__")
    results = get(API_URL, {"q": scientific_name, "per_page": 30, "locale": "en"}).json()["results"]
    taxa = [
        t for t in results
        # Exact name and group: a text search also returns similar or homonymous species
        if t.get("name") == scientific_name and (t.get("iconic_taxon_name") or "None") == iconic_name
    ]
    with Image.open(path) as f:
        local, local_size = thumbnail(f), f.size

    closest = None
    for taxon in taxa:
        seen = set()
        for source in ("default", "all"):
            if source == "default":
                photos = [taxon.get("default_photo")]
            else:
                # The default photo may have changed since the download: check the other photos
                details = get(f"{API_URL}/{taxon['id']}").json()["results"]
                photos = [p.get("photo") for p in details[0].get("taxon_photos", [])] if details else []
            for photo in photos:
                if not photo or photo["id"] in seen:
                    continue
                seen.add(photo["id"])
                difference = image_difference(local, local_size, photo)
                if difference is None:
                    continue
                # The pixels decide, not the name: the same species has many photos by different authors.
                if difference <= MAX_DIFFERENCE:
                    return taxon, photo, difference
                closest = difference if closest is None else min(closest, difference)
    return (taxa[0] if taxa else None), None, closest


def main():
    test_names = set(json.loads((PROJECT_ROOT / "data/splits.json").read_text(encoding="utf-8"))["test"])
    # The test photos come first: they are the ones shown in the report
    paths = sorted(PHOTOS_DIR.glob("*.png"), key=lambda p: (p.stem not in test_names, p.name))

    rows = {}
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, encoding="utf-8-sig", newline="") as f:
            rows = {row["file"]: row for row in csv.DictReader(f) if row["status"] != "error"}

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    for i, path in enumerate(paths, start=1):
        if path.name in rows:
            continue
        _, scientific_name, common_name = path.stem.split("__")
        row = dict.fromkeys(FIELDS, "")
        row.update(
            file=path.name, in_test_split=path.stem in test_names,
            scientific_name=scientific_name, common_name=common_name,
        )
        try:
            taxon, photo, difference = find_photo(path)
        except (RuntimeError, requests.RequestException, KeyError, ValueError) as error:
            row["status"] = "error"
            print(f"  {type(error).__name__}, run the script again later to retry this photo")
        else:
            row["status"] = "verified" if photo else "unverified"
            row["image_difference"] = "" if difference is None else round(difference, 2)
            if taxon:
                row["taxon_page"] = f"https://www.inaturalist.org/taxa/{taxon['id']}"
            if photo:
                row["attribution"] = photo.get("attribution") or ""
                # iNaturalist gives no licence code when the author keeps all rights
                row["license"] = photo.get("license_code") or "all rights reserved"
                row["photo_id"] = photo["id"]
                row["photo_page"] = f"https://www.inaturalist.org/photos/{photo['id']}"
        rows[path.name] = row
        print(f"{i}/{len(paths)} {row['status']} {row['license']}")
        with open(OUTPUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows[p.name] for p in paths if p.name in rows)

    for label, group in [("test split", [r for r in rows.values() if str(r["in_test_split"]) == "True"]), ("all", list(rows.values()))]:
        counts = {}
        for row in group:
            key = row["license"] or row["status"]
            counts[key] = counts.get(key, 0) + 1
        print(f"{label}: {counts}")


if __name__ == "__main__":
    main()
