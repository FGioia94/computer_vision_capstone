import torch
from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
import numpy as np
import torch
import cv2
from PIL import Image
from tensorflow import keras
from pathlib import Path
from functools import lru_cache

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# (seed, strength, guidance_scale) for each attempt
ATTEMPTS = [(42, 0.6, 7.0), (43, 0.6, 7.0), (44, 0.7, 6.0), (45, 0.8, 6.0)]
NEGATIVE_PROMPT = "cartoon, drawing, illustration, painting, flat colors, outlines, text"

# Load the models only once and reuse them for every image
@lru_cache(maxsize=1)
def load_models():
    controlnet_id = "lllyasviel/control_v11f1p_sd15_depth"
    # Our fine-tuned ControlNet: it was trained to be guided by a 12-colour image of the animal
    # instead of a depth map, so shape, pose and colour areas all come from the playblast.
    controlnet = ControlNetModel.from_pretrained( 
        PROJECT_ROOT / "models/animal_controlnet_kmeans12_v5",
    torch_dtype=torch.float16,
    )
    sd_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

    # float16 halves the GPU memory, with no visible loss at inference time.
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        sd_id,
        controlnet=controlnet,
        torch_dtype=torch.float16
    ).to("cuda")

    playblast_render_classificator = keras.models.load_model(PROJECT_ROOT / "models/playblast_render_binary_classification_v2/playblast_render_binary_classification.keras")
    return pipe, playblast_render_classificator

def generate(prompt, img, confidence_treshold = 0.7, max_retries = 3, attempts_log = None):

    def preprocess(img):
        with Image.open(img) as f:
            img = np.array(f.convert("RGBA"))
            
        # The renderer saves the animal silhouette in the alpha channel: it is an exact mask, no segmentation needed.
        # Extract the alpha channel
        max_value = np.iinfo(img.dtype).max
        alpha = img[:, :, 3].astype(np.float32) / max_value
        rgb = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB).astype(np.float32)
        rgb *= 255.0 / max_value
        gray = np.full(rgb.shape, 128, dtype=np.float32)
        # Alpha compositing: out = foreground * alpha + background * (1 - alpha).
        # Soft alpha values keep the fur edges smooth. Gray 128 is the same background used in the dataset.
        img_gray_background = (
            rgb * alpha[:, :, None] + gray * (1 - alpha[:, :, None])
        ).clip(0, 255).astype(np.uint8)
        # Threshold alpha and reject images with no visible subject.
        ys, xs = np.where(alpha > 0)
        if xs.size == 0:
            raise ValueError("The image has no non-transparent subject pixels.")

        # Find the starting and ending coordinates of the non-transparent region
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        # Compute the width and height of the bounding box and the longest side
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        longest_side = max(bw, bh)

        # Compute the center coordinates and the padded side length
        pad = int(longest_side*0.1)
        cx = (x1 + x2)//2
        cy = (y1 + y2)//2
        side2 = longest_side + 2*pad

        # Keep the square crop centered, then pad portions outside the image bounds.
        H, W = img_gray_background.shape[:2]
        crop_x0 = cx - side2 // 2
        crop_y0 = cy - side2 // 2
        crop_x1 = crop_x0 + side2
        crop_y1 = crop_y0 + side2
        src_x0, src_y0 = max(0, crop_x0), max(0, crop_y0)
        src_x1, src_y1 = min(W, crop_x1), min(H, crop_y1)
        pad_left, pad_top = src_x0 - crop_x0, src_y0 - crop_y0
        pad_right, pad_bottom = crop_x1 - src_x1, crop_y1 - src_y1

        crop = img_gray_background[src_y0:src_y1, src_x0:src_x1]
        crop_square = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(128, 128, 128),
        )
        # INTER_AREA averages pixels when shrinking (no aliasing), cubic is smoother when enlarging.
        interpolation = cv2.INTER_AREA if side2 > 512 else cv2.INTER_CUBIC
        crop512 = cv2.resize(crop_square, (512, 512), interpolation=interpolation)

        alpha_crop = alpha[src_y0:src_y1, src_x0:src_x1]
        alpha_square = cv2.copyMakeBorder(
            alpha_crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        # Nearest neighbour does not blend values, so the mask borders are not smoothed before the threshold.
        alpha512 = cv2.resize(alpha_square, (512, 512), interpolation=cv2.INTER_NEAREST)
        mask = (alpha512 > 0.5).astype(np.uint8) * 255
        # crop position, side and original frame size, needed to paste the result back
        placement = (int(crop_x0), int(crop_y0), int(side2), (W, H))
        return Image.fromarray(crop512), mask, placement

    def inference(img):
        pipe, playblast_render_classificator = load_models()
        best_img, best_confidence = None, -1.0
        # Diffusion is stochastic: another seed gives another image of the same animal.
        # Try until the classifier accepts one, and keep the best score if none is accepted.
        for seed, strength, guidance_scale in ATTEMPTS[:max_retries + 1]:
            # img2img: noise is added to the playblast and then removed following the prompt.
            # strength = how much noise (0 keeps the input, 1 ignores it), guidance = how strongly to follow the
            # prompt, conditioning scale = how strongly the ControlNet imposes the structure of control_image.
            result = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=img,
                control_image=img,
                strength=strength,
                num_inference_steps=30,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=0.65,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).images[0]
            # Same input as in training: 224x224 RGB in [0, 1]. The output is the probability of "real photo".
            X = np.asarray([result.resize((224, 224), Image.BILINEAR)]) / 255.0
            confidence = float(playblast_render_classificator.predict(X, verbose=0)[0][0])
            print(f"seed={seed} strength={strength} guidance={guidance_scale} confidence={confidence:.3f}")
            if attempts_log is not None:
                attempts_log.append({"seed": seed, "strength": strength, "guidance_scale": guidance_scale, "confidence": confidence})
            if confidence > best_confidence:
                best_img, best_confidence = result, confidence
            if confidence > confidence_treshold:
                break

        return best_img

    def postprocess(base_img, result_img, mask, placement):
        # morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # closing (close holes)
        # Closing = dilation then erosion, opening = erosion then dilation.
        # A small 3x3 kernel cleans the mask without eating thin parts such as horns and tails.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # opening (remove small dots)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # color correction
        # LAB separates lightness (L) from colour (A, B), so colour can be corrected without touching the light.
        gen = cv2.cvtColor(np.array(result_img), cv2.COLOR_RGB2LAB).astype(np.float32)
        ref = cv2.cvtColor(np.array(base_img), cv2.COLOR_RGB2LAB).astype(np.float32)
        animal = mask > 0
        amount = 0.4

        # Partial color transfer (based on Reinhard et al., 2001): shift the mean and std of
        # the LAB chroma channels (A, B) towards the playblast, inside the animal mask only.
        # L is left unchanged to keep the generated lighting; `amount` controls the strength.

        for c in (1, 2):
            g, r = gen[animal, c], ref[animal, c]
            matched = (g - g.mean()) / (g.std() + 1e-6) * r.std() + r.mean()
            gen[animal, c] = (1 - amount) * g + amount * matched

        out = cv2.cvtColor(np.clip(gen, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
                
        # apply mask
        out = np.array(out)
        # Erode, then blur: the soft edge stays inside the animal, so no generated background leaks in.
        alpha = cv2.GaussianBlur(cv2.erode(mask, kernel), (3, 3), 0).astype(np.float32) / 255.0

        # paste back at the original position and size
        x, y, side, original_size = placement
        out = Image.fromarray(out).resize((side, side), Image.LANCZOS)
        alpha = Image.fromarray((alpha * 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
        # The background is replaced with flat gray: only the animal is generated content.
        canvas = Image.new("RGB", original_size, (128, 128, 128))
        canvas.paste(out, (x, y), alpha)
        return canvas

    base_img, mask, placement = preprocess(img)
    result_img = inference(base_img)
    final_img = postprocess(base_img, result_img, mask, placement)
    return result_img, final_img


if __name__ == "__main__":
    _, final_img = generate("A photorealistic image of a sheep", PROJECT_ROOT / "data/test/sheep/beauty/beauty_Image0002.png",)
    final_img.show()

