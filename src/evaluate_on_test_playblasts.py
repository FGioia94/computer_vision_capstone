"""Run the full pipeline on every playblast view in data/test and save the results in data/rendered."""
import pipeline
import os
from pipeline import PROJECT_ROOT

def create_images():
    for animal in os.listdir(PROJECT_ROOT / "data/test"):
        output_dir = f"{PROJECT_ROOT}/data/rendered/{animal}"
        os.makedirs(output_dir, exist_ok=True)
        # The folder name is the only text the model gets: shape and colours come from the image.
        prompt = f"A photorealistic image of a {animal.replace('_', ' ')}"
        for img in os.listdir(f"{PROJECT_ROOT}/data/test/{animal}/beauty"):
            base_render, final_img = pipeline.generate(prompt, f"{PROJECT_ROOT}/data/test/{animal}/beauty/{img}")
            base_render_name = img.replace(".png", "__ai_render_base.png")
            final_render_name = img.replace(".png", "__ai_render_final.png")
            base_render.save(f"{output_dir}/{base_render_name}")
            final_img.save(f"{output_dir}/{final_render_name}")

create_images()