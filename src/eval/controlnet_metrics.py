"""Image generation and metrics used to compare ControlNet checkpoints."""

import json
import zlib
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm


IMAGE_SIZE = 512
BACKGROUND_GRAY = 128


@dataclass
class GenerationSettings:
    steps: int = 30
    guidance_scale: float = 7.5
    conditioning_scale: float = 1.0
    seed: int = 42


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_mask(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("L")) > 127


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def load_pipeline(base_model, controlnet_path, device, dtype):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    controlnet = ControlNetModel.from_pretrained(controlnet_path)
    # The safety checker replaces false positives with black images, which would
    # silently corrupt the metrics on animal photographs.
    pipeline = StableDiffusionControlNetPipeline.from_pretrained(
        base_model,
        controlnet=controlnet,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device, dtype)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def _weights_fingerprint(controlnet_path) -> str:
    path = Path(controlnet_path)
    if not path.is_dir():
        return str(controlnet_path)
    weights = sorted(path.glob("*.safetensors"))
    return " ".join(f"{path}/{f.name}:{f.stat().st_mtime_ns}" for f in weights)


def generate_images(
    items: pd.DataFrame,
    condition_column: str,
    controlnet_path,
    base_model: str,
    output_dir,
    settings: GenerationSettings,
    device,
    dtype,
) -> dict[str, Path]:
    """Generate one image per row of ``items`` and return their paths by id.

    Images already generated with the same weights, prompts and settings are
    reused. Each id has its own seed, shared by every model being compared.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    description = {
        "settings": asdict(settings),
        "weights": _weights_fingerprint(controlnet_path),
        "base_model": base_model,
        "items": {
            row.id: [
                row.caption,
                str(getattr(row, condition_column)),
                Path(getattr(row, condition_column)).stat().st_mtime_ns,
            ]
            for row in items.itertuples()
        },
    }
    description_path = output_dir / "generation.json"
    if description_path.is_file():
        previous = json.loads(description_path.read_text(encoding="utf-8"))
        if previous != description:
            for path in output_dir.glob("*.png"):
                path.unlink()
    description_path.write_text(json.dumps(description, indent=2), encoding="utf-8")

    paths = {row.id: output_dir / f"{row.id}.png" for row in items.itertuples()}
    pending = [row for row in items.itertuples() if not paths[row.id].is_file()]
    if not pending:
        return paths

    pipeline = load_pipeline(base_model, controlnet_path, device, dtype)
    for row in tqdm(pending, desc=output_dir.name):
        condition = Image.fromarray(load_rgb(getattr(row, condition_column)))
        seed = settings.seed + zlib.crc32(row.id.encode("utf-8"))
        image = pipeline(
            prompt=row.caption,
            image=condition,
            num_inference_steps=settings.steps,
            guidance_scale=settings.guidance_scale,
            controlnet_conditioning_scale=settings.conditioning_scale,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
        temporary_path = paths[row.id].with_suffix(".tmp")
        image.save(temporary_path, format="PNG")
        temporary_path.replace(paths[row.id])
    return paths


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def gray_border_fraction(image: np.ndarray, tolerance=22, min_coverage=0.9) -> float:
    """Share of the image covered by neutral gray bands along the edges.

    The training photos were padded with RGB 128, and a fine-tuned model can
    learn to draw that padding. Bands are peeled from the four edges as long as
    a whole row or column is close to that gray.
    """
    values = image.astype(np.int16)
    is_gray = (np.abs(values - BACKGROUND_GRAY).max(axis=2) <= tolerance) & (
        np.ptp(values, axis=2) <= 12
    )
    top, bottom, left, right = 0, image.shape[0], 0, image.shape[1]
    changed = True
    while changed and top < bottom and left < right:
        changed = False
        if is_gray[top, left:right].mean() >= min_coverage:
            top, changed = top + 1, True
        elif is_gray[bottom - 1, left:right].mean() >= min_coverage:
            bottom, changed = bottom - 1, True
        elif is_gray[top:bottom, left].mean() >= min_coverage:
            left, changed = left + 1, True
        elif is_gray[top:bottom, right - 1].mean() >= min_coverage:
            right, changed = right - 1, True
    kept = max(0, bottom - top) * max(0, right - left)
    return 1 - kept / (image.shape[0] * image.shape[1])


def tolerant_iou(expected: np.ndarray, actual: np.ndarray, tolerance_px=6) -> float:
    """IoU that ignores a thin band around the expected contour.

    Fur leaves the silhouette of the playblast by construction, so pixels within
    ``tolerance_px`` of the contour are not counted.
    """
    kernel = np.ones((2 * tolerance_px + 1,) * 2, np.uint8)
    expected_u8 = expected.astype(np.uint8)
    band = cv2.dilate(expected_u8, kernel) != cv2.erode(expected_u8, kernel)
    counted = ~band
    union = ((expected | actual) & counted).sum()
    if union == 0:
        # A subject thinner than the band: fall back to the plain IoU.
        counted = np.ones_like(band)
        union = (expected | actual).sum()
    return float((expected & actual & counted).sum() / union) if union else 0.0


class SubjectSegmenter:
    """Foreground mask of a generated image.

    The model is named explicitly because the rembg default changes between
    versions, which would make the IoU of different runs incomparable. This one
    is also small enough to stay in memory next to CLIP.
    """

    def __init__(self, model_name="isnet-general-use"):
        from rembg import new_session

        self.session = new_session(model_name)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        from rembg import remove

        mask = remove(Image.fromarray(image), session=self.session, only_mask=True)
        return np.array(mask.convert("L")) > 127


class ClipClassifier:
    """Zero-shot classifier: turns generated images into predicted classes."""

    def __init__(self, device, model_name="openai/clip-vit-large-patch14"):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def predict(self, images, prompts: dict[str, str], batch_size=8) -> pd.DataFrame:
        """Return one row per image with the probability of every class."""
        probabilities = []
        for start in range(0, len(images), batch_size):
            inputs = self.processor(
                text=list(prompts.values()),
                images=[Image.fromarray(im) for im in images[start:start + batch_size]],
                return_tensors="pt",
                padding=True,
            ).to(self.device)
            logits = self.model(**inputs).logits_per_image
            probabilities.append(logits.softmax(dim=-1).cpu().numpy())
        return pd.DataFrame(np.concatenate(probabilities), columns=list(prompts))


class SimilarityMetrics:
    """LPIPS, SSIM and PSNR against the real photo, on the subject only.

    The playblast says nothing about the background, so a different but
    plausible background must not count as an error.
    """

    def __init__(self, device):
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.device = device
        # The LPIPS weights bundled with torchmetrics use the legacy pickle format,
        # which recent PyTorch versions refuse to load with weights_only=True.
        with patch.object(torch, "load", partial(torch.load, weights_only=False)):
            lpips = LearnedPerceptualImagePatchSimilarity("alex", normalize=True)
        self.lpips = lpips.to(device)

    @torch.no_grad()
    def __call__(self, generated, target, mask) -> dict[str, float]:
        from torchmetrics.functional.image import structural_similarity_index_measure

        def prepare(image):
            image = np.where(mask[..., None], image, BACKGROUND_GRAY).astype(np.float32)
            tensor = torch.from_numpy(image / 255).permute(2, 0, 1)[None]
            return tensor.to(self.device)

        first, second = prepare(generated), prepare(target)
        inside = torch.from_numpy(mask).to(self.device)
        _, ssim_map = structural_similarity_index_measure(
            first, second, data_range=1.0, return_full_image=True
        )
        error = ((first - second) ** 2)[0][:, inside].mean().clamp_min(1e-10)
        return {
            "lpips": self.lpips(first, second).item(),
            "ssim": ssim_map[0][:, inside].mean().item(),
            "psnr": (-10 * torch.log10(error)).item(),
        }


def kernel_inception_distance(real_images, generated_images, device, seed=42):
    """KID (mean, standard deviation). Preferred to FID with a few dozen images."""
    from torchmetrics.image.kid import KernelInceptionDistance

    subset_size = min(30, len(real_images), len(generated_images))
    if subset_size < 2:
        return float("nan"), float("nan")
    metric = KernelInceptionDistance(subsets=100, subset_size=subset_size).to(device)
    for images, real in ((real_images, True), (generated_images, False)):
        for start in range(0, len(images), 8):
            batch = torch.from_numpy(np.stack(images[start:start + 8])).permute(0, 3, 1, 2)
            metric.update(batch.to(device), real=real)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        mean, std = metric.compute()
    return mean.item(), std.item()


def bootstrap_interval(values, seed=42, samples=2000) -> tuple[float, float]:
    """95% confidence interval of the mean."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).choice(values, (samples, len(values)))
    low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


# --------------------------------------------------------------------------
# Blender playblasts
# --------------------------------------------------------------------------


def prepare_render(path) -> tuple[np.ndarray, np.ndarray]:
    """Turn an RGBA render into the (playblast RGB, alpha) pair used in training.

    Same steps as baseline.ipynb: neutral gray background and a square crop
    around the subject with a 10% margin.
    """
    render = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if render is None or render.ndim != 3 or render.shape[2] != 4:
        raise ValueError(f"Not a readable RGBA image: {path}")
    render = render.astype(np.float32) / np.iinfo(render.dtype).max
    rgb, alpha = render[:, :, 2::-1] * 255, render[:, :, 3]
    rgb = rgb * alpha[..., None] + BACKGROUND_GRAY * (1 - alpha[..., None])

    ys, xs = np.where(alpha > 0.05)
    if xs.size == 0:
        raise ValueError(f"The render has no visible subject: {path}")
    longest = max(np.ptp(xs), np.ptp(ys)) + 1
    side = int(longest * 1.2)
    x0 = int((xs.min() + xs.max() + 1) / 2 - side / 2)
    y0 = int((ys.min() + ys.max() + 1) / 2 - side / 2)
    pad = max(0, -x0, -y0, x0 + side - alpha.shape[1], y0 + side - alpha.shape[0])
    rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), constant_values=BACKGROUND_GRAY)
    alpha = np.pad(alpha, pad)
    window = np.s_[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    interpolation = cv2.INTER_AREA if side > IMAGE_SIZE else cv2.INTER_CUBIC
    size = (IMAGE_SIZE, IMAGE_SIZE)
    rgb = cv2.resize(rgb[window], size, interpolation=interpolation)
    alpha = cv2.resize(alpha[window], size, interpolation=cv2.INTER_LINEAR)
    return rgb.clip(0, 255).astype(np.uint8), (alpha.clip(0, 1) * 255).astype(np.uint8)


def collect_renders(test_root, output_dir, views_per_animal=3):
    """Prepare evenly spaced views of every animal; also list unreadable files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, unreadable = [], []
    for animal_dir in sorted(path for path in Path(test_root).iterdir() if path.is_dir()):
        readable = []
        for path in sorted((animal_dir / "beauty").glob("*.png")):
            try:
                # Pillow rejects truncated files that OpenCV would partly decode.
                with Image.open(path) as image:
                    image.load()
                readable.append(path)
            except (OSError, SyntaxError):
                unreadable.append(path)
        count = min(views_per_animal, len(readable))
        # Turntables are circular: do not take both the first and the last view.
        for index in np.linspace(0, len(readable), count, endpoint=False).astype(int):
            path = readable[index]
            animal = animal_dir.name
            identifier = f"{animal}_{path.stem}"
            rgb, alpha = prepare_render(path)
            files = {
                "playblast": output_dir / f"{identifier}_playblast.png",
                "alpha": output_dir / f"{identifier}_alpha.png",
            }
            for key, array in (("playblast", rgb), ("alpha", alpha)):
                # Rewriting an identical file would invalidate the image cache.
                if not files[key].is_file():
                    Image.fromarray(array).save(files[key])
            article = "an" if animal[0] in "aeiou" else "a"
            rows.append(
                {
                    "id": identifier,
                    "animal": animal,
                    "caption": f"a photorealistic wildlife photograph of {article} {animal}",
                    **files,
                }
            )
    return pd.DataFrame(rows), unreadable


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class Evaluator:
    """Score a set of images against their items, keeping the models loaded."""

    def __init__(self, device, clip_model="openai/clip-vit-large-patch14"):
        self.device = device
        self.segment = SubjectSegmenter()
        self.classifier = ClipClassifier(device, clip_model)
        self.similarity = SimilarityMetrics(device)

    def score(self, items, paths, class_column, class_prompts) -> pd.DataFrame:
        """One row per image. LPIPS/SSIM/PSNR need a ``target`` column in items."""
        images = [load_rgb(paths[identifier]) for identifier in items["id"]]
        probabilities = self.classifier.predict(images, class_prompts)
        rows = []
        for position, row in enumerate(items.itertuples()):
            image, mask = images[position], load_mask(row.alpha)
            true_class = getattr(row, class_column)
            result = {
                "id": row.id,
                "true_class": true_class,
                "predicted_class": probabilities.iloc[position].idxmax(),
                "true_class_probability": probabilities.iloc[position][true_class],
                "iou": tolerant_iou(mask, self.segment(image)),
                "border_fraction": gray_border_fraction(image),
            }
            if hasattr(row, "target"):
                result |= self.similarity(image, load_rgb(row.target), mask)
            rows.append(result)
        scores = pd.DataFrame(rows)
        scores["correct"] = scores["true_class"] == scores["predicted_class"]
        scores["has_border"] = scores["border_fraction"] > 0.02
        return scores

    def kid(self, real_paths, generated_paths) -> tuple[float, float]:
        return kernel_inception_distance(
            [load_rgb(path) for path in real_paths],
            [load_rgb(path) for path in generated_paths],
            self.device,
        )


# Metric name -> whether a higher value is better.
METRIC_DIRECTIONS = {
    "lpips": False,
    "ssim": True,
    "psnr": True,
    "iou": True,
    "correct": True,
    "has_border": False,
}


def summarize(scores_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and 95% interval of every available metric, one row per model."""
    rows = {}
    for model, scores in scores_by_model.items():
        rows[model] = {}
        for metric in METRIC_DIRECTIONS:
            if metric not in scores:
                continue
            values = scores[metric].astype(float)
            rows[model][metric] = values.mean()
            low, high = bootstrap_interval(values)
            rows[model][f"{metric}_low"], rows[model][f"{metric}_high"] = low, high
    return pd.DataFrame(rows).T


def rank_checkpoints(summary: pd.DataFrame, metrics: dict[str, bool]) -> pd.Series:
    """Average rank over the metrics (1 = best); ties keep the earlier checkpoint."""
    ranks = pd.DataFrame(
        {
            metric: summary[metric].rank(ascending=not higher_is_better)
            for metric, higher_is_better in metrics.items()
        }
    )
    return ranks.mean(axis=1).sort_values(kind="stable")
