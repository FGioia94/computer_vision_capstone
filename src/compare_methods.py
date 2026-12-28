"""Compare the full pipeline with simpler methods on the test animals and playblasts.

Every method gets the same input, prompt, seed (42), strength, guidance and post-processing:
  sd15        Stable Diffusion 1.5 img2img, no ControlNet
  depth_cn    standard depth ControlNet, conditioned on a depth map
  v5_first    fine-tuned ControlNet, first attempt only (no classifier, no retry)
  pipeline    full pipeline, images already saved in data/rendered

Images already generated are kept. To rebuild only the grids: python src/compare_methods.py --grids-only
"""
import csv
import json
import sys

import cv2
import matplotlib
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

import pipeline
from evaluate_on_test_split import load_input
from pipeline import PROJECT_ROOT

# Backend without windows: figures are only saved to files
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA / "rendered/comparison"
SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEPTH_CN_ID = "lllyasviel/control_v11f1p_sd15_depth"
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"  # same model as the dataset depth maps
NEW_METHODS = ["sd15", "depth_cn", "v5_first"]
COLUMNS = {
    "input": "Input",
    "sd15": "SD 1.5 img2img",
    "depth_cn": "Standard depth\nControlNet",
    "v5_first": "Fine-tuned v5,\nfirst attempt",
    "pipeline": "Full pipeline",
}


def list_items():
    # "Primates" is excluded: its source photo is a collage of people and monkeys
    names = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))["test"]
    items = []
    for name in sorted(n for n in names if "Primates" not in n):
        _, scientific_name, common_name = name.split("__")
        items.append({
            "set": "test_split", "id": name,
            "species": scientific_name if common_name == "No common name" else common_name,
            "input": DATA / f"clustered/{name}__clustered.png",
            "pipeline": DATA / f"rendered/test_split/{name}__ai_render_final.png",
        })
    for beauty in sorted((DATA / "test").glob("*/beauty/*.png")):
        animal = beauty.parents[1].name
        final = DATA / "rendered" / animal / f"{beauty.stem}__ai_render_final.png"
        if final.exists():
            items.append({
                "set": "playblasts", "id": f"{animal}_{beauty.stem}",
                "species": animal.replace("_", " "), "input": beauty, "pipeline": final,
            })
    for item in items:
        for method in NEW_METHODS:
            item[method] = OUTPUT_DIR / method / item["set"] / f"{item['id']}.png"
    return items


class AcceptFirst:
    """Replaces the classifier, so generate() keeps its first attempt."""

    def predict(self, X, verbose=0):
        return [[1.0]]


def estimate_depth(image, processor, model):
    # Same recipe as the dataset: background to 0, then min-max to 0-255
    inputs = processor(images=image, return_tensors="pt").to("cuda")
    with torch.no_grad():
        depth = model(**inputs).predicted_depth.squeeze().float().cpu().numpy()
    depth = cv2.resize(depth, image.size, interpolation=cv2.INTER_CUBIC)
    # The background is exactly gray 128, so every pixel that differs from it belongs to the animal.
    # Closing fills the small holes left by gray areas inside the animal.
    animal = (np.abs(np.array(image).astype(int) - 128).max(2) > 3).astype(np.uint8)
    animal = cv2.morphologyEx(animal, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return Image.fromarray(cv2.normalize(depth * animal, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))


def generate_images(items):
    for method in NEW_METHODS:
        todo = [item for item in items if not item[method].exists()]
        if not todo:
            continue
        depth_models = None
        if method == "sd15":
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(SD_ID, torch_dtype=torch.float16)
        else:
            source = DEPTH_CN_ID if method == "depth_cn" else PROJECT_ROOT / "models/animal_controlnet_kmeans12_v5"
            controlnet = ControlNetModel.from_pretrained(source, torch_dtype=torch.float16)
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                SD_ID, controlnet=controlnet, torch_dtype=torch.float16
            )
        pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        if method == "depth_cn":
            depth_models = (
                AutoImageProcessor.from_pretrained(DEPTH_ID),
                AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).to("cuda").eval(),
            )

        for i, item in enumerate(todo, start=1):
            print(f"{method} {i}/{len(todo)}")

            def run(**kwargs):
                if method == "sd15":
                    del kwargs["control_image"], kwargs["controlnet_conditioning_scale"]
                elif method == "depth_cn":
                    if item["set"] == "test_split":
                        with Image.open(DATA / f"depths/{item['id']}__depth.png") as f:
                            depth = f.convert("RGB")
                    else:
                        depth = estimate_depth(kwargs["image"], *depth_models).convert("RGB")
                    depth_path = OUTPUT_DIR / "depth_maps" / item["set"] / f"{item['id']}.png"
                    depth_path.parent.mkdir(parents=True, exist_ok=True)
                    depth.save(depth_path)
                    # The standard ControlNet was trained on depth maps, so it must get one instead of the colours
                    kwargs["control_image"] = depth
                return pipe(**kwargs)

            # generate() does the same pre- and post-processing for every method
            pipeline.load_models = lambda: (run, AcceptFirst())
            source = load_input(item["id"]) if item["set"] == "test_split" else item["input"]
            base, final = pipeline.generate(f"A photorealistic image of a {item['species']}", source, max_retries=0)
            if base.getbbox() is None:
                print("WARNING: black output (safety checker), animal left out of the metrics")
                final = base
            item[method].parent.mkdir(parents=True, exist_ok=True)
            final.save(item[method])
        del pipe, depth_models
        torch.cuda.empty_cache()


# The two loaders and the reference photos follow compute_fid.py
def load_square(item, method):
    img = Image.open(item[method]).convert("RGB")
    if item["set"] == "test_split":
        mask = Image.open(DATA / f"alphas/{item['id']}__alpha.png").convert("L").resize(img.size)
        return Image.composite(img, Image.new("RGB", img.size, (128, 128, 128)), mask)
    alpha = Image.open(item["input"]).convert("RGBA").getchannel("A")
    img = Image.composite(img, Image.new("RGB", img.size, (128, 128, 128)), alpha)
    x1, y1, x2, y2 = alpha.getbbox()
    side = int(max(x2 - x1, y2 - y1) * 1.2)
    square = Image.new("RGB", (side, side), (128, 128, 128))
    square.paste(img, (side // 2 - (x1 + x2) // 2, side // 2 - (y1 + y2) // 2))
    return square


def load_photo(name):
    img = Image.open(DATA / f"rgbsquare/{name}__rgbsquare.png").convert("RGB")
    mask = Image.open(DATA / f"alphas/{name}__alpha.png").convert("L").resize(img.size)
    return Image.composite(img, Image.new("RGB", img.size, (128, 128, 128)), mask)


def to_tensor(img):
    img = img.resize((299, 299), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].cuda()


def compute_metrics(items):
    test_names = {item["id"] for item in items if item["set"] == "test_split"}
    photos = [p.stem.removesuffix("__rgbsquare") for p in sorted((DATA / "rgbsquare").glob("*.png"))]
    photos = [n for n in photos if n not in test_names and "Primates" not in n]
    photo_tensors = [to_tensor(load_photo(n)) for n in photos]

    rows = []
    for set_name, subset_size in [("test_split", 30), ("playblasts", 50)]:
        in_set = [item for item in items if item["set"] == set_name]
        selected = [i for i in in_set if all(Image.open(i[m]).convert("RGB").getbbox() for m in NEW_METHODS)]
        # The real features are the same for every method: compute them once and reset only the fake ones
        fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).cuda()
        kid = KernelInceptionDistance(subset_size=min(subset_size, len(selected)), reset_real_features=False).cuda()
        for tensor in photo_tensors:
            fid.update(tensor, real=True)
            kid.update(tensor, real=True)
        for method in COLUMNS:
            for item in selected:
                fake = to_tensor(load_square(item, method))
                fid.update(fake, real=False)
                kid.update(fake, real=False)
            torch.manual_seed(0)  # same KID subsets for every method
            kid_mean, kid_std = kid.compute()
            rows.append({
                "set": set_name, "method": method, "n_images": len(selected), "n_black_excluded": len(in_set) - len(selected),
                "n_photos": len(photos), "fid": fid.compute().item(), "kid": kid_mean.item(), "kid_std": kid_std.item(),
            })
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
            fid.reset()
            kid.reset()
    write_csv(OUTPUT_DIR / "metrics.csv", rows)


def compute_lpips(items):
    # Perceptual distance from the real photo of the same animal (lower = closer)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="squeeze", normalize=True).cuda()
    rows = []
    for item in items:
        if item["set"] != "test_split":
            continue
        if not all(Image.open(item[m]).convert("RGB").getbbox() for m in NEW_METHODS):
            continue
        photo = to_tensor(load_photo(item["id"])) / 255.0
        for method in COLUMNS:
            image = load_square(item, method)
            with torch.no_grad():
                distance = lpips(to_tensor(image) / 255.0, photo).item()
            lpips.reset()
            rows.append({"id": item["id"], "method": method, "lpips": distance})
    write_csv(OUTPUT_DIR / "lpips_per_image.csv", rows)
    for method in COLUMNS:
        values = [r["lpips"] for r in rows if r["method"] == method]
        print(f"LPIPS to own photo, {method}: {np.mean(values):.4f} (n={len(values)})")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_grid(rows, path, methods=tuple(COLUMNS), labels=None):
    height = 7.75 * len(rows) / len(methods) + 0.35
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(10, height), squeeze=False)
    labels = labels or [item["species"].capitalize() for item in rows]
    for item, label, row in zip(rows, labels, axes):
        source = np.array(load_square(item, "input")).astype(int)
        size = source.shape[0]
        ys, xs = np.nonzero(np.abs(source - 128).max(2) > 3)
        # Same 4:3 window around the animal for the whole row
        height = 1.08 * max(ys.max() - ys.min(), 0.75 * (xs.max() - xs.min())) / size
        cx, cy = (xs.max() + xs.min()) / 2 / size, (ys.max() + ys.min()) / 2 / size
        for ax, method in zip(row, methods):
            ax.imshow(np.array(load_square(item, method)), extent=(0, 1, 1, 0), interpolation="lanczos")
            # Changing the axes limits zooms on the animal without resampling the image twice
            ax.set_xlim(cx - height * 2 / 3, cx + height * 2 / 3)
            ax.set_ylim(cy + height / 2, cy - height / 2)
            ax.set_facecolor((128 / 255,) * 3)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row[0].set_ylabel(label, fontsize=8)
    for ax, method in zip(axes[0], methods):
        ax.set_title(COLUMNS[method], fontsize=9)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_grids(items):
    # Every example is chosen by position, fixed before seeing the results
    test = [item for item in items if item["set"] == "test_split"]
    views = {}
    for item in items:
        if item["set"] == "playblasts":
            views.setdefault(item["species"], []).append(item)
    animals = sorted(views)
    test_rows = test[::8]
    playblast_rows = [views[a][3] for a in animals[::2]][:4]
    make_grid(test_rows, OUTPUT_DIR / "grid_test_split.png")
    make_grid(playblast_rows, OUTPUT_DIR / "grid_playblasts.png")
    make_grid(test_rows[::2] + playblast_rows[::2], OUTPUT_DIR / "grid_main.png")

    # Standard against fine-tuned ControlNet, on animals that are not in the grids above
    others = test[4::16] + [views[a][3] for a in animals[1::4]][:2]
    make_grid(others, OUTPUT_DIR / "grid_standard_vs_finetuned.png", methods=("input", "depth_cn", "v5_first"))

    # Same animal from four angles: every 3rd playblast animal, views 1, 4, 7 and 10
    for animal in animals[::3]:
        rows = views[animal][:10:3]
        labels = [f"View {int(item['id'][-4:])}" for item in rows]
        make_grid(rows, OUTPUT_DIR / f"grid_angles_{animal.replace(' ', '_')}.png", labels=labels)


def main():
    items = list_items()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--grids-only" not in sys.argv:
        print(f"{len(items)} inputs, up to {len(items) * len(NEW_METHODS)} images to generate")
        generate_images(items)
    make_grids(items)
    if "--grids-only" not in sys.argv:
        compute_metrics(items)
        compute_lpips(items)
    print("Done:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
