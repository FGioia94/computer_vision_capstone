import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from io import BytesIO
import os
import re
import json
import argparse
import random
from functools import lru_cache
from contextlib import ExitStack
import cv2
import numpy as np


TAXON_PREFIX_PATTERN = (
    r"(?:mammals|birds|reptiles|amphibians|fish|insects|arachnids)"
)
GENERATED_IMAGE_PATTERN = re.compile(
    rf"^{TAXON_PREFIX_PATTERN}"
    r"_.*_(?:rgb|alpha|depth|clustered)\.png$"
)
GENERATED_OBSERVATION_IMAGE_PATTERN = re.compile(
    rf"^{TAXON_PREFIX_PATTERN}_.+_(?P<observation_id>\d+)"
    r"_(?:rgb|alpha|depth|clustered)\.png$"
)
TAXON_IDS = {
    "mammals": 40151,
    "birds": 3,
    "reptiles": 26036,
    "amphibians": 20978,
    "fish": 47178,
    "insects": 47158,
}
EXPECTED_TAXON_NAMES = {"fish": "Actinopterygii"}


SPLIT_SHARES = {"train": 0.8, "validation": 0.1, "test": 0.1}
DEFAULT_BATCH_SIZE = 12
MAX_CONSECUTIVE_FAILURES = 10


@lru_cache(maxsize=1)
def _http_session():
    retries = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def http_get(url, params=None):
    """GET with retries for dropped connections, rate limits and server errors."""
    response = _http_session().get(url, params=params, timeout=30)
    response.raise_for_status()
    return response


def download_image(url) -> Image.Image:
    image = Image.open(BytesIO(http_get(url).content))
    # rembg applies the EXIF rotation, so apply it here too: otherwise the mask
    # of a rotated photo would not line up with the photo.
    return ImageOps.exif_transpose(image)


@lru_cache(maxsize=None)
def check_taxon_name(taxon_name) -> None:
    """Raise if the iNaturalist id of a taxon belongs to another taxon."""
    expected_name = EXPECTED_TAXON_NAMES.get(taxon_name)
    if expected_name is None:
        return
    taxon_id = TAXON_IDS[taxon_name]
    response = http_get(f"https://api.inaturalist.org/v1/taxa/{taxon_id}")
    results = response.json().get("results", [])
    actual_name = results[0].get("name") if results else None
    if actual_name != expected_name:
        raise ValueError(
            f"iNaturalist taxon {taxon_id} for {taxon_name!r} resolved to "
            f"{actual_name!r}, expected {expected_name!r}."
        )


def fetch_inaturalist_data(
    amount_per_taxon=50,
    excluded_observation_ids=None,
    prepare_image=None,
    rejected_observation_ids=None,
):
    """Download random observations, returned as {taxon: {id: (species, image)}}.

    If prepare_image is given, its result is stored instead of the photo. When
    it returns None the photo is unusable: its id is added to
    rejected_observation_ids and another observation is fetched in its place.
    A photo that cannot be downloaded or read is replaced in the same way.
    """
    excluded_observation_ids = excluded_observation_ids or set()
    if rejected_observation_ids is None:
        rejected_observation_ids = set()
    data = {key: {} for key in TAXON_IDS}
    consecutive_failures = 0
    for taxon_name, taxon_id in TAXON_IDS.items():
        requested_count = (
            amount_per_taxon.get(taxon_name, 0)
            if isinstance(amount_per_taxon, dict)
            else amount_per_taxon
        )
        if requested_count <= 0:
            continue

        check_taxon_name(taxon_name)
        page_size = min(max(requested_count * 2, 50), 200)
        empty_pages = 0
        rejected_count = 0
        print(f"fetching random data for {taxon_name}")
        for page in range(1, 21):
            result = http_get(
                "https://api.inaturalist.org/v1/observations",
                params={
                    "taxon_id": taxon_id,
                    "per_page": page_size,
                    "page": page,
                    "photos": True,
                    "photo_license": "cc-by",
                    "order_by": "random",
                },
            )
            observations = result.json()["results"]
            count_before_page = len(data[taxon_name]) + rejected_count

            for observation in observations:
                observation_id = observation.get("id")
                if observation_id is None:
                    continue
                if str(observation_id) in excluded_observation_ids:
                    continue
                if str(observation_id) in rejected_observation_ids:
                    continue
                if observation_id in data[taxon_name]:
                    continue

                photos = observation.get("photos", [])
                if not photos:
                    continue

                taxon = observation.get("taxon")
                if not isinstance(taxon, dict):
                    continue
                if (
                    taxon_name == "fish"
                    and taxon.get("id") != taxon_id
                    and taxon_id not in (taxon.get("ancestor_ids") or [])
                ):
                    raise ValueError(
                        f"iNaturalist returned observation {observation_id} "
                        f"outside the fish taxon {taxon_id}."
                    )
                species_name = taxon.get("name") or observation.get("species_guess")
                if not species_name:
                    print(
                        f"Skipping observation {observation_id}: no taxon name"
                    )
                    continue

                image_url = photos[0]["url"].replace("square", "original")
                try:
                    result_image = download_image(image_url)
                    if prepare_image is not None:
                        result_image = prepare_image(result_image)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        raise RuntimeError(
                            f"{consecutive_failures} photos in a row failed."
                        ) from error
                    rejected_observation_ids.add(str(observation_id))
                    rejected_count += 1
                    print(
                        f"Skipping observation {observation_id}: {error}; "
                        "trying another one"
                    )
                    continue
                consecutive_failures = 0
                if prepare_image is not None:
                    if result_image is None:
                        rejected_observation_ids.add(str(observation_id))
                        rejected_count += 1
                        print(
                            f"Skipping observation {observation_id}: no square "
                            "crop fits inside the photo; trying another one"
                        )
                        continue
                data[taxon_name][observation_id] = (species_name, result_image)
                if len(data[taxon_name]) >= requested_count:
                    break

            if len(data[taxon_name]) + rejected_count == count_before_page:
                empty_pages += 1
                if empty_pages >= 3:
                    break
            else:
                empty_pages = 0

            if len(data[taxon_name]) >= requested_count:
                break
            if len(observations) < page_size:
                break

        if len(data[taxon_name]) < requested_count:
            print(
                f"Warning: requested {requested_count} new {taxon_name}, "
                f"but found {len(data[taxon_name])}."
            )
    return data


def choose_split(split_counts) -> str:
    """Return the split that the next observation of a taxon should join.

    The first three observations cover all the splits. After that, the split
    furthest below its share of the total is chosen.
    """
    for split_name in SPLIT_SHARES:
        if split_counts[split_name] == 0:
            return split_name
    total = sum(split_counts.values()) + 1
    return max(
        SPLIT_SHARES,
        key=lambda name: SPLIT_SHARES[name] * total - split_counts[name],
    )


def split_observations(data, existing_records, seed=42):
    """Assign new observations to splits, counting those already saved.

    A batch holds only a few observations per taxon, so the 80/10/10 shares are
    kept over the whole dataset and not within each batch.
    """
    rng = random.Random(seed)
    splits = {split_name: [] for split_name in SPLIT_SHARES}

    for taxon, observations in data.items():
        split_counts = {
            split_name: sum(record["taxon"] == taxon for record in records)
            for split_name, records in existing_records.items()
        }
        items = sorted(observations.items(), key=lambda item: str(item[0]))
        rng.shuffle(items)
        for observation_id, (species_name, image) in items:
            split_name = choose_split(split_counts)
            split_counts[split_name] += 1
            splits[split_name].append(
                (taxon, observation_id, species_name, image)
            )

    return splits


def safe_filename_part(value: str) -> str:
    safe_value = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("._-")
    return safe_value or "unknown_species"


def clear_previous_outputs(output_dir: str, dataset_root: str) -> None:
    for filename in os.listdir(output_dir) if os.path.isdir(output_dir) else []:
        if GENERATED_IMAGE_PATTERN.fullmatch(filename):
            os.remove(os.path.join(output_dir, filename))

    for split_name in ("train", "validation", "test"):
        split_dir = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_dir):
            continue
        for filename in os.listdir(split_dir):
            path = os.path.join(split_dir, filename)
            if filename.lower().endswith(".png") or filename == "metadata.jsonl":
                if os.path.isfile(path):
                    os.remove(path)

    manifest_path = os.path.join(dataset_root, "splits.jsonl")
    if os.path.isfile(manifest_path):
        os.remove(manifest_path)


def load_existing_records(dataset_root: str, output_dir: str):
    records_by_split = {"train": [], "validation": [], "test": []}
    seen_observation_ids = set()

    for split_name, records in records_by_split.items():
        metadata_path = os.path.join(dataset_root, split_name, "metadata.jsonl")
        if not os.path.isfile(metadata_path):
            continue

        with open(metadata_path, encoding="utf-8") as metadata_file:
            lines = metadata_file.readlines()
        valid_lines = []
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if line_number == len(lines) and not line.endswith("\n"):
                    print(
                        f"Discarding incomplete final metadata line in "
                        f"{metadata_path}"
                    )
                    break
                raise ValueError(
                    f"Invalid JSON in {metadata_path} at line {line_number}."
                )
            valid_lines.append(line if line.endswith("\n") else line + "\n")
            observation_id = str(record["observation_id"])
            if observation_id in seen_observation_ids:
                raise ValueError(
                    f"Observation {observation_id} appears in more than one "
                    "existing dataset record."
                )

            filename = record["file_name"]
            target_path = os.path.join(dataset_root, split_name, filename)
            stem = os.path.splitext(filename)[0]
            required_outputs = [
                target_path,
                *(
                    os.path.join(output_dir, f"{stem}_{suffix}.png")
                    for suffix in ("rgb", "alpha", "depth", "clustered")
                ),
            ]
            missing = [
                path for path in required_outputs if not os.path.isfile(path)
            ]
            if missing:
                raise RuntimeError(
                    f"Incomplete existing record at {metadata_path}:"
                    f"{line_number}; missing {missing[0]}. "
                    "Run without --append to rebuild the dataset."
                )

            seen_observation_ids.add(observation_id)
            records.append(record)

        if len(valid_lines) < len([line for line in lines if line.strip()]):
            with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                metadata_file.writelines(valid_lines)

    return records_by_split, seen_observation_ids


def clear_orphaned_outputs(
    output_dir: str, dataset_root: str, records_by_split
) -> None:
    completed_ids = {
        str(record["observation_id"])
        for records in records_by_split.values()
        for record in records
    }
    for filename in os.listdir(output_dir):
        match = GENERATED_OBSERVATION_IMAGE_PATTERN.fullmatch(filename)
        if match and match.group("observation_id") not in completed_ids:
            os.remove(os.path.join(output_dir, filename))

    for split_name, records in records_by_split.items():
        split_dir = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_dir):
            continue
        known_files = {record["file_name"] for record in records}
        for filename in os.listdir(split_dir):
            if filename.lower().endswith(".png") and filename not in known_files:
                path = os.path.join(split_dir, filename)
                if os.path.isfile(path):
                    os.remove(path)


def write_manifest(dataset_root: str, project_root: str, output_dir: str) -> None:
    manifest_path = os.path.join(dataset_root, "splits.jsonl")
    temporary_path = manifest_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as manifest_file:
        for split_name in ("train", "validation", "test"):
            metadata_path = os.path.join(
                dataset_root, split_name, "metadata.jsonl"
            )
            if not os.path.isfile(metadata_path):
                continue
            with open(metadata_path, encoding="utf-8") as metadata_file:
                for line in metadata_file:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    filename = record["file_name"]
                    stem = os.path.splitext(filename)[0]
                    target_path = os.path.join(
                        dataset_root, split_name, filename
                    )
                    manifest_record = {
                        "split": split_name,
                        "taxon": record["taxon"],
                        # Missing in older records, whose taxon id is unknown.
                        "taxon_id": record.get("taxon_id"),
                        "taxon_name": record.get("taxon_name"),
                        "species": record["species"],
                        "observation_id": str(record["observation_id"]),
                        "target": os.path.relpath(
                            target_path, project_root
                        ).replace(os.sep, "/"),
                        "playblast": os.path.relpath(
                            os.path.join(
                                output_dir, f"{stem}_clustered.png"
                            ),
                            project_root,
                        ).replace(os.sep, "/"),
                    }
                    manifest_file.write(
                        json.dumps(manifest_record, ensure_ascii=False) + "\n"
                    )
    os.replace(temporary_path, manifest_path)


def remove_background(image: Image.Image, session=None):
    from rembg import remove
    return remove(image, session=session)


@lru_cache(maxsize=1)
def _load_depth_estimator():
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return processor, model, device


def estimate_depth(image: Image.Image):
    import torch

    processor, model, device = _load_depth_estimator()
    pic = np.array(image.convert("RGB"))
    alpha = np.array(image.convert("RGBA"))[:, :, 3] / 255.0

    inputs = processor(images=pic, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    predicted_depth = outputs.predicted_depth.squeeze().cpu().numpy()

    # Resize the predicted depth map to match the 512x512 input image.
    depth = cv2.resize(
        predicted_depth,
        (pic.shape[1], pic.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    # Normalize the relative depth values to 8-bit grayscale for saving and display.
    depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Apply the original transparency mask to the estimated depth map.
    depth_with_bg_removed = (
        depth_vis.astype(np.float32) * alpha.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)
    return Image.fromarray(depth_with_bg_removed)

def find_square_crop(alpha):
    """Return (x0, y0, side) of a square around the subject, or None.

    The square contains the subject plus a 10% margin. It is centered on the
    subject and, if it would cross a photo border, moved back inside. None means
    that it cannot fit without padding, or that the mask has no foreground.
    """
    height, width = alpha.shape
    ys, xs = np.where(alpha > 0.05)
    if xs.size == 0:
        return None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    longest_side = int(max(x_max - x_min, y_max - y_min)) + 1
    side = longest_side + 2 * int(np.ceil(longest_side * 0.10))
    if side > min(width, height):
        return None

    x0 = int(np.floor((x_min + x_max + 1) / 2 - side / 2))
    y0 = int(np.floor((y_min + y_max + 1) / 2 - side / 2))
    x0 = min(max(x0, 0), width - side)
    y0 = min(max(y0, 0), height - side)
    return x0, y0, side


def alpha_channel(image_no_bg):
    alpha = np.asarray(image_no_bg.convert("RGBA"))[:, :, 3]
    return alpha.astype(np.float32) / 255.0


def crop_images(image, image_no_bg, depth):
    # Crop the photo, alpha mask, and raw depth using the same square, which
    # always lies inside the photo so that no padding is needed.
    rgb_source = np.asarray(image.convert("RGB"))
    alpha_source = alpha_channel(image_no_bg)
    depth_source = np.asarray(depth, dtype=np.float32)

    height, width = alpha_source.shape
    if rgb_source.shape[:2] != (height, width) or depth_source.shape != (height, width):
        raise ValueError(
            f"Photo, alpha, and depth must align: {rgb_source.shape[:2]}, "
            f"{alpha_source.shape}, {depth_source.shape}"
        )

    square_crop = find_square_crop(alpha_source)
    if square_crop is None:
        raise ValueError("No square crop around the subject fits inside the photo.")
    x0, y0, side = square_crop

    rgb_square = rgb_source[y0:y0 + side, x0:x0 + side]
    alpha_square = alpha_source[y0:y0 + side, x0:x0 + side]
    depth_square = depth_source[y0:y0 + side, x0:x0 + side]

    crop_rgb_512 = cv2.resize(rgb_square, (512, 512), interpolation=cv2.INTER_AREA)
    crop_alpha_512 = cv2.resize(alpha_square, (512, 512), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    crop_depth_512 = cv2.resize(depth_square, (512, 512), interpolation=cv2.INTER_LINEAR)

    threshold = 0.05
    crop_depth_masked_512 = crop_depth_512 * (crop_alpha_512 > threshold)
    _2_percentile_depth = np.percentile(crop_depth_masked_512[crop_alpha_512 > threshold], 2)
    _98_percentile_depth = np.percentile(crop_depth_masked_512[crop_alpha_512 > threshold], 98)

    normalized_depth = np.clip((crop_depth_masked_512 - _2_percentile_depth) / (_98_percentile_depth - _2_percentile_depth), 0, 1)

    return [
        crop_rgb_512,
        crop_alpha_512,
        normalized_depth,
    ]


def prepare_crops(image, session=None):
    """Return the 512x512 RGB, alpha and depth crops, or None if unusable."""
    image_no_bg = remove_background(image, session=session)
    # Check the crop first: depth estimation is wasted on a rejected photo.
    if find_square_crop(alpha_channel(image_no_bg)) is None:
        return None
    return crop_images(image, image_no_bg, estimate_depth(image_no_bg))


def sobel(crop_rgb_512, depth, alpha, threshold=0.05):
    # applying Sobel filters to compute surface normals from the normalized depth map. 
    # The Sobel operator calculates the gradient of the image intensity, which can be used 
    # to estimate the orientation of surfaces in 3D space.
    sobelx = cv2.Sobel(depth, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(depth, cv2.CV_64F, 0, 1, ksize=5)

    # stacking the negative gradients along with a constant channel of ones to form a 3D normal vector for each pixel.
    normal = np.dstack((-sobelx, -sobely, np.ones_like(depth)))
    normalized_normal = (normal - normal.min()) / (normal.max() - normal.min())

    light_source = np.array([0.9, 0.1, 1])  # Light coming from the camera direction
    # Normalize the light source vector
    light_source = light_source / np.linalg.norm(light_source)

    lambert_diffuse_scalar_product = normalized_normal @ light_source
    lambert_diffuse_scalar_product.min(), lambert_diffuse_scalar_product.max()
    lambert_diffuse_scalar_product_clamped = np.clip(lambert_diffuse_scalar_product, 0, 1)
    lambert_diffuse_scalar_product_clamped_masked = lambert_diffuse_scalar_product_clamped * (alpha > threshold)


    # 0.6 amount of directional light and 0.4 amount of ambient light.
    lambert = (lambert_diffuse_scalar_product_clamped_masked * 0.6) +  0.4

    decimal_crop_rgb_512 = (crop_rgb_512 / 255.0).astype(np.float32)
    # multiplying the RGB values of the cropped image with the Lambertian shading values to produce a final shaded image that combines both color and depth information.
    # newaxis is used to add an extra dimension to the Lambertian shading array so that it can be broadcasted correctly across the RGB channels of the image.
    # otherwise, the Lambertian shading is a 2D array (height x width), while the RGB image is a 3D array (height x width x 3). By adding a new axis, we make the Lambertian shading a 3D array (height x width x 1), allowing it to be multiplied element-wise with the RGB image.
    rgb_lambert = decimal_crop_rgb_512 * lambert.astype(np.float32)[..., np.newaxis]

    grey_background = np.full(crop_rgb_512.shape, 0.5, dtype=np.float32)
    alpha_float = alpha.astype(np.float32)
    inverted_alpha = 1.0 - alpha_float

    blended_image_float = (
        grey_background * inverted_alpha[..., np.newaxis]
        + rgb_lambert * alpha_float[..., np.newaxis]
    ).clip(0, 1)
    blended_image = (blended_image_float * 255.0).astype(np.uint8)

    return blended_image 

def kmeans_clustering(blended_image, alpha):
    # conversion from RGB to LAB for K means clustering
    # Convert from RGB to LAB.
    lab_full = cv2.cvtColor(blended_image, cv2.COLOR_RGB2LAB).astype(np.float32)

    mask = alpha > 0.05
    # Select only foreground LAB pixels, producing shape (N, 3).
    masked_lab = lab_full[mask]

    k = 8

    # clustering with K-means is a common technique for color quantization, where the goal is to reduce the number of colors in an image while 
    # preserving its visual appearance. By converting the RGB image to the LAB color space, we can perform clustering based on perceptual 
    # differences in color, which often yields better results than clustering in the RGB space.
    # LAB space is designed to be more perceptually uniform, meaning that the Euclidean distance between colors in this space 
    # corresponds more closely to human perception of color differences. This makes it a better choice for clustering tasks where we want to group similar colors together.


    kmeans = cv2.kmeans(
        masked_lab,
        k,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2),
        10,
        cv2.KMEANS_RANDOM_CENTERS
    )

    cluster_labels = kmeans[1].reshape(-1)
    labeled_image = np.zeros(mask.shape, dtype=np.int32)
    labeled_image[mask] = cluster_labels

    color_centers = kmeans[2].astype(np.uint8)
    color_centers.shape
    clustered_image = np.zeros_like(lab_full, dtype=np.uint8)
    for i in range(k):
        cluster_pixels = mask & (labeled_image == i)
        clustered_image[cluster_pixels] = color_centers[i]

    rgb_clustered_image = cv2.cvtColor(clustered_image, cv2.COLOR_LAB2RGB)
    alpha_float = alpha.astype(np.float32)[..., np.newaxis]
    grey_background = np.full(rgb_clustered_image.shape, 128, dtype=np.float32)
    clustered_composite = (
        rgb_clustered_image.astype(np.float32) * alpha_float
        + grey_background * (1.0 - alpha_float)
    ).clip(0, 255).astype(np.uint8)

    return clustered_composite



def batch_taxon_counts(
    total_count: int,
    batch_index: int,
    existing_taxon_counts: dict[str, int] | None = None,
) -> dict[str, int]:
    taxon_names = list(TAXON_IDS)
    existing_taxon_counts = existing_taxon_counts or {}
    counts = {taxon: 0 for taxon in taxon_names}
    tie_order = {
        taxon: (index - batch_index) % len(taxon_names)
        for index, taxon in enumerate(taxon_names)
    }
    for _ in range(total_count):
        taxon = min(
            taxon_names,
            key=lambda name: (
                existing_taxon_counts.get(name, 0) + counts[name],
                tie_order[name],
            ),
        )
        counts[taxon] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare the synthetic animal dataset."
    )
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--amount-per-taxon",
        type=int,
        help="New observations per animal group (default: 50).",
    )
    sampling.add_argument(
        "--total-observations",
        type=int,
        help="Total number of new observations, fetched and processed in batches.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Observations downloaded, processed and saved at a time "
            f"(default: {DEFAULT_BATCH_SIZE})."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Add random observations to existing dataset splits.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.amount_per_taxon is not None and args.amount_per_taxon < 1:
        parser.error("--amount-per-taxon must be at least 1.")
    if args.total_observations is not None and args.total_observations < 1:
        parser.error("--total-observations must be at least 1.")

    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
    output_dir = os.path.join(project_root, "data", "animals")
    dataset_root = os.path.join(project_root, "data", "lora", "dataset")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(dataset_root, exist_ok=True)

    if args.append:
        existing_records, excluded_observation_ids = load_existing_records(
            dataset_root, output_dir
        )
    else:
        existing_records = {"train": [], "validation": [], "test": []}
        excluded_observation_ids = set()
    initial_counts = {
        split: len(records) for split, records in existing_records.items()
    }
    current_taxon_counts = {taxon: 0 for taxon in TAXON_IDS}
    for records in existing_records.values():
        for record in records:
            current_taxon_counts[record["taxon"]] += 1
    added_counts = {"train": 0, "validation": 0, "test": 0}

    if args.total_observations is not None:
        total_requested = args.total_observations
    else:
        amount_per_taxon = args.amount_per_taxon or 50
        total_requested = amount_per_taxon * len(TAXON_IDS)
    batch_plan = [
        min(args.batch_size, total_requested - start)
        for start in range(0, total_requested, args.batch_size)
    ]
    # With --total-observations, new observations even out the existing taxa.
    # With --amount-per-taxon, every taxon gets the same number of new ones.
    planned_taxon_counts = {taxon: 0 for taxon in TAXON_IDS}

    print(
        f"Requesting up to {total_requested} new observations "
        f"in {len(batch_plan)} batch(es)"
        f"{' (append mode)' if args.append else ' (clean rebuild mode)'}"
    )

    # Needed while fetching, to replace photos that cannot be cropped to a square.
    from rembg import new_session

    background_session = new_session()
    _load_depth_estimator()
    rejected_observation_ids = set()

    initialized = False
    completed_observations = 0

    def print_resume_hint(exc_type, exc_value, traceback):
        if exc_type is None:
            return
        print(
            f"\nStopped after saving {completed_observations}/{total_requested} "
            "observations."
        )
        if completed_observations:
            print(
                "The saved ones are kept. To generate the rest, run again with: "
                "--append --total-observations "
                f"{total_requested - completed_observations} "
                f"--batch-size {args.batch_size}"
            )
        else:
            print("Nothing new was saved: run the same command again.")

    with ExitStack() as stack:
        stack.push(print_resume_hint)
        for batch_index, batch_count in enumerate(batch_plan):
            taxon_counts = batch_taxon_counts(
                batch_count,
                batch_index,
                current_taxon_counts
                if args.total_observations is not None
                else planned_taxon_counts,
            )
            for taxon, count in taxon_counts.items():
                planned_taxon_counts[taxon] += count

            print(
                f"\nFetching batch {batch_index + 1}/{len(batch_plan)} "
                f"({sum(taxon_counts.values())} requested)"
            )
            data = fetch_inaturalist_data(
                taxon_counts,
                excluded_observation_ids=excluded_observation_ids,
                prepare_image=lambda image: prepare_crops(
                    image, session=background_session
                ),
                rejected_observation_ids=rejected_observation_ids,
            )
            fetched_count = sum(len(observations) for observations in data.values())
            if fetched_count == 0:
                print("No new usable observations in this batch; skipping.")
                continue

            splits = split_observations(
                data, existing_records, seed=args.seed + batch_index
            )

            if not initialized:
                if args.append and excluded_observation_ids:
                    clear_orphaned_outputs(
                        output_dir, dataset_root, existing_records
                    )
                    write_manifest(dataset_root, project_root, output_dir)
                else:
                    clear_previous_outputs(output_dir, dataset_root)

                for split_name in splits:
                    os.makedirs(
                        os.path.join(dataset_root, split_name), exist_ok=True
                    )
                metadata_files = {
                    split_name: stack.enter_context(
                        open(
                            os.path.join(
                                dataset_root, split_name, "metadata.jsonl"
                            ),
                            "a" if args.append else "w",
                            encoding="utf-8",
                        )
                    )
                    for split_name in splits
                }
                manifest_file = stack.enter_context(
                    open(
                        os.path.join(dataset_root, "splits.jsonl"),
                        "a",
                        encoding="utf-8",
                    )
                )
                initialized = True

            print(
                f"Fetched {fetched_count}/{sum(taxon_counts.values())} "
                "observations for this batch."
            )
            for split_name, observations in splits.items():
                split_dir = os.path.join(dataset_root, split_name)
                print(
                    f"{split_name}: processing {len(observations)} "
                    f"observations"
                )

                for index, (
                    taxon,
                    observation_id,
                    species_name,
                    (crop_rgb, crop_alpha, crop_depth),
                ) in enumerate(observations, start=1):
                    blended_image = sobel(
                        crop_rgb, crop_depth, crop_alpha
                    )
                    clustered_image = kmeans_clustering(
                        blended_image, crop_alpha
                    )
                    filename_stem = (
                        f"{taxon}_{safe_filename_part(species_name)}_"
                        f"{observation_id}"
                    )
                    crops = {
                        "rgb": crop_rgb,
                        "alpha": crop_alpha,
                        "depth": crop_depth,
                        "clustered": clustered_image,
                    }
                    for name, crop in crops.items():
                        output_path = os.path.join(
                            output_dir, f"{filename_stem}_{name}.png"
                        )
                        if name in {"alpha", "depth"}:
                            crop_image = Image.fromarray(
                                (crop * 255).astype(np.uint8)
                            )
                        else:
                            crop_image = Image.fromarray(
                                crop.astype(np.uint8)
                            )
                        crop_image.save(output_path)

                    training_filename = f"{filename_stem}.png"
                    target_path = os.path.join(
                        split_dir, training_filename
                    )
                    Image.fromarray(
                        crop_rgb.astype(np.uint8)
                    ).save(target_path)
                    caption_record = {
                        "file_name": training_filename,
                        "text": (
                            "a photorealistic wildlife photograph of "
                            f"{species_name}"
                        ),
                        "taxon": taxon,
                        "taxon_id": TAXON_IDS[taxon],
                        "taxon_name": EXPECTED_TAXON_NAMES.get(taxon),
                        "species": species_name,
                        "observation_id": str(observation_id),
                    }
                    manifest_record = {
                        "split": split_name,
                        "taxon": taxon,
                        "taxon_id": TAXON_IDS[taxon],
                        "taxon_name": EXPECTED_TAXON_NAMES.get(taxon),
                        "species": species_name,
                        "observation_id": str(observation_id),
                        "target": os.path.relpath(
                            target_path, project_root
                        ).replace(os.sep, "/"),
                        "playblast": os.path.relpath(
                            os.path.join(
                                output_dir,
                                f"{filename_stem}_clustered.png",
                            ),
                            project_root,
                        ).replace(os.sep, "/"),
                    }
                    metadata_files[split_name].write(
                        json.dumps(caption_record, ensure_ascii=False) + "\n"
                    )
                    metadata_files[split_name].flush()
                    existing_records[split_name].append(caption_record)
                    manifest_file.write(
                        json.dumps(manifest_record, ensure_ascii=False) + "\n"
                    )
                    manifest_file.flush()
                    observation_key = str(observation_id)
                    excluded_observation_ids.add(observation_key)
                    current_taxon_counts[taxon] += 1
                    added_counts[split_name] += 1
                    completed_observations += 1
                    print(
                        f"batch {batch_index + 1}/{len(batch_plan)} "
                        f"{split_name}: {index}/{len(observations)} "
                        f"({completed_observations}/{total_requested} overall)"
                    )

    if not initialized:
        raise RuntimeError("No usable new observations were generated.")

    for split_name in ("train", "validation", "test"):
        print(
            f"{split_name}: added {added_counts[split_name]}, "
            f"total {initial_counts[split_name] + added_counts[split_name]}"
        )
    print(
        f"Completed {completed_observations}/{total_requested} requested "
        f"observations. Manifest: {os.path.join(dataset_root, 'splits.jsonl')}"
    )


if __name__ == "__main__":
    main()



# # Show the normalized depth map.
# cv2.imshow('Depth', depth_vis)

# # Wait for a key press before closing the preview window.
# cv2.waitKey(0)

# # Close all OpenCV windows.
# cv2.destroyAllWindows()
