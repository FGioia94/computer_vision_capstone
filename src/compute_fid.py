"""Measure how close the images are to real photos, before and after the pipeline (FID and KID)."""
import json
import numpy as np
import torch
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

from pipeline import PROJECT_ROOT

DATA = PROJECT_ROOT / "data"
names = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))["test"]
# Excluded: the source photo of this file is a collage of people and monkeys.
names = [n for n in names if "Primates" not in n]
print(len(names))  # expected: 30

# Same gray background for real and generated images: otherwise the metrics would also
# measure differences in the background. 299x299 is the input size of the Inception network.
def load(path, name):
    img = Image.open(path).convert("RGB")
    mask = Image.open(DATA / f"alphas/{name}__alpha.png").convert("L").resize(img.size)
    gray = Image.new("RGB", img.size, (128, 128, 128))
    img = Image.composite(img, gray, mask).resize((299, 299), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].cuda()

# FID: Inception turns every image into 2048 features; the real and the generated features are
# summarised by mean and covariance, and FID is the distance between the two Gaussians.
# KID compares the same features with a polynomial kernel on random subsets. It has no bias on
# small sets, while FID is too high with few images. For both, lower = closer to real photos.
def evaluate(pattern):
    fid = FrechetInceptionDistance(feature=2048).cuda()
    kid = KernelInceptionDistance(subset_size=15).cuda()
    for name in names:
        real = load(DATA / f"rgbsquare/{name}__rgbsquare.png", name)
        fake = load(DATA / pattern.format(name), name)
        for metric in (fid, kid):
            metric.update(real, real=True)
            metric.update(fake, real=False)
    return fid.compute().item(), kid.compute()[0].item()

print("before (FID, KID):", evaluate("clustered/{}__clustered.png"))
print("after  (FID, KID):", evaluate("rendered/test_split/{}__ai_render_final.png"))

# Reference: real photos of animals outside the test set, so the inputs are not
# compared with the same photos they were derived from
suffix = "__rgbsquare"
ref_names = [p.stem.removesuffix(suffix) for p in sorted((DATA / "rgbsquare").glob("*.png"))]
ref_names = [n for n in ref_names if n not in names and "Primates" not in n]
print(len(ref_names))  # expected: about 336

# KID is repeated on many random subsets: the std shows how much the result depends on them.
def evaluate_unpaired(pattern):
    fid = FrechetInceptionDistance(feature=2048).cuda()
    kid = KernelInceptionDistance(subset_size=30).cuda()
    for name in ref_names:
        real = load(DATA / f"rgbsquare/{name}{suffix}.png", name)
        fid.update(real, real=True)
        kid.update(real, real=True)
    for name in names:
        fake = load(DATA / pattern.format(name), name)
        fid.update(fake, real=False)
        kid.update(fake, real=False)
    mean, std = kid.compute()
    return fid.compute().item(), mean.item(), std.item()

for label, pattern in [
    # Real photos against real photos: the best score we can expect with so few images
    ("real test photos", "rgbsquare/{}__rgbsquare.png"),
    ("before", "clustered/{}__clustered.png"),
    ("after", "rendered/test_split/{}__ai_render_final.png"),
]:
    print(label, "(FID, KID, KID std):", evaluate_unpaired(pattern))


pairs = []
for beauty in sorted((DATA / "test").glob("*/beauty/*.png")):
    animal = beauty.parents[1].name
    final = DATA / "rendered" / animal / f"{beauty.stem}__ai_render_final.png"
    if final.exists():
        pairs.append((beauty, final))
print("playblast pairs:", len(pairs))  # expected: 97

# Playblasts are 1920x1080 with a small animal: crop a square around it, as in the dataset,
# or the metrics would mostly see empty background.
def load_crop(path, beauty):
    alpha = Image.open(beauty).convert("RGBA").getchannel("A")
    img = Image.open(path).convert("RGB")
    img = Image.composite(img, Image.new("RGB", img.size, (128, 128, 128)), alpha)
    x1, y1, x2, y2 = alpha.getbbox()
    side = int(max(x2 - x1, y2 - y1) * 1.2)
    square = Image.new("RGB", (side, side), (128, 128, 128))
    square.paste(img, (side // 2 - (x1 + x2) // 2, side // 2 - (y1 + y2) // 2))
    square = square.resize((299, 299), Image.BICUBIC)
    return torch.from_numpy(np.array(square)).permute(2, 0, 1)[None].cuda()

def evaluate_playblasts(use_final):
    fid = FrechetInceptionDistance(feature=2048).cuda()
    kid = KernelInceptionDistance(subset_size=50).cuda()
    for name in ref_names:
        real = load(DATA / f"rgbsquare/{name}{suffix}.png", name)
        fid.update(real, real=True)
        kid.update(real, real=True)
    for beauty, final in pairs:
        fake = load_crop(final if use_final else beauty, beauty)
        fid.update(fake, real=False)
        kid.update(fake, real=False)
    mean, std = kid.compute()
    return fid.compute().item(), mean.item(), std.item()

print("playblasts before (FID, KID, KID std):", evaluate_playblasts(False))
print("playblasts after  (FID, KID, KID std):", evaluate_playblasts(True))