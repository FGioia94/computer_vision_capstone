"""Run the full pipeline on the test animals of the dataset split and log every attempt."""
import csv
import io
import json

from PIL import Image

import pipeline
from pipeline import PROJECT_ROOT

# Animals never seen in training. Every attempt is logged, so we can count how often the retry is used.
OUTPUT_DIR = PROJECT_ROOT / "data/rendered/test_split"
FIELDS = ["animal", "attempt", "seed", "strength", "guidance_scale", "confidence", "selected", "black_output"]


def load_input(name):
    # Clustered image + its alpha mask = same RGBA input as a playblast render
    with Image.open(PROJECT_ROOT / f"data/clustered/{name}__clustered.png") as f:
        rgba = f.convert("RGB")
    with Image.open(PROJECT_ROOT / f"data/alphas/{name}__alpha.png") as f:
        rgba.putalpha(f.convert("L"))
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def create_images():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "attempts.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(FIELDS)

    names = json.loads((PROJECT_ROOT / "data/splits.json").read_text(encoding="utf-8"))["test"]
    for i, name in enumerate(names, start=1):
        base_path = OUTPUT_DIR / f"{name}__ai_render_base.png"
        final_path = OUTPUT_DIR / f"{name}__ai_render_final.png"
        # Never overwrite: finished animals are skipped, so the script can be restarted
        if final_path.exists():
            continue
        print(f"{i}/{len(names)}")

        _, scientific_name, common_name = name.split("__")
        species = scientific_name if common_name == "No common name" else common_name
        attempts = []
        base_render, final_img = pipeline.generate(
            f"A photorealistic image of a {species}", load_input(name), attempts_log=attempts
        )

        # The Stable Diffusion safety checker replaces blocked images with black ones
        black = base_render.convert("RGB").getbbox() is None
        if black:
            print("WARNING: black output (safety checker), images not saved")
        # Same rule as pipeline.py: the attempt with the highest classifier score is the one kept.
        best = max(range(len(attempts)), key=lambda k: attempts[k]["confidence"])
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            for k, attempt in enumerate(attempts):
                csv.DictWriter(f, FIELDS).writerow(
                    {"animal": name, "attempt": k + 1, **attempt, "selected": k == best, "black_output": black}
                )
        if not black:
            base_render.save(base_path)
            final_img.save(final_path)


if __name__ == "__main__":
    create_images()
