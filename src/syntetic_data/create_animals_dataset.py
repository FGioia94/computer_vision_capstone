import requests
import pprint
from PIL import Image
from io import BytesIO
import os
import cv2
import numpy as np
def fetch_inaturalist_data(amount_per_taxon=1) -> dict[str, list[Image.Image]]:
    taxon_dict = {
        "mammals": 40151,
        "birds": 3,
        "reptiles": 26036,
        "amphibians": 20978,
        "fish": 40151,
        "insects": 47158,
        "arachnids": 47158
    }
    data = {key: [] for key in taxon_dict.keys()}
    for taxon_name, taxon_id in taxon_dict.items():
        result = requests.get("https://api.inaturalist.org/v1/observations",
                              params={"taxon_id": taxon_id,
                                      "per_page": amount_per_taxon,
                                      "photos": True,
                                      "photo_license": "cc-by"})
        print(f"fetching data for {taxon_name}")
        if result.status_code == 200:
            for observation in result.json()["results"]:
                if "photos" in observation and len(observation["photos"]) > 0:
                    requested_image = requests.get(observation["photos"][0]["url"].replace("square", "original"))
                    if requested_image.status_code == 200:
                        result_image = Image.open(BytesIO(requested_image.content))
                        data[taxon_name].append(result_image)   
    return data

def remove_background(image: Image.Image):
    from rembg import remove
    image_no_bg = remove(image)
    return image_no_bg

def estimate_depth(image: Image.Image):


    # Import the generic Hugging Face classes for image preprocessing and depth estimation.
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    
    pic = np.array(image.convert("RGB"))
    alpha = np.array(image.convert("RGBA"))[:, :, 3] / 255.0

    # Load the image processor configuration for Depth Anything V2 Small.
    processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")

    # Load the pretrained depth model weights.
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")

    # Move the model to GPU for faster inference.
    model.to("cuda")

    # Switch to evaluation mode (disables training-specific behavior like dropout).
    model.eval()

    # Preprocess result_image into model-ready tensors and move them to GPU.
    inputs = processor(images=pic, return_tensors="pt").to("cuda")

    # Run a forward pass to predict depth.
    outputs = model.forward(**inputs)

    # Extract depth tensor, detach from graph, remove singleton dims, move to CPU, convert to NumPy.
    predicted_depth = outputs.predicted_depth.detach().squeeze().cpu().numpy()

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

def crop_images(image, image_no_bg, depth, crop_size = (512, 512)):
    def square_crop_with_padding(array, fill_value):
            cropped = array[source_y0:source_y1, source_x0:source_x1]
            padding = ((pad_top, pad_bottom), (pad_left, pad_right))
            if cropped.ndim == 3:
                padding += ((0, 0),)
            return np.pad(cropped, padding, mode="constant", constant_values=fill_value)
    
    # Crop the photo, alpha mask, and raw depth using the same subject-centered square.
    rgb_source = np.asarray(image.convert("RGB"))
    alpha_source = np.asarray(image_no_bg.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
    depth_source = np.asarray(depth, dtype=np.float32)

    height, width = alpha_source.shape
    if rgb_source.shape[:2] != (height, width) or depth_source.shape != (height, width):
        raise ValueError(
            f"Photo, alpha, and depth must align: {rgb_source.shape[:2]}, "
            f"{alpha_source.shape}, {depth_source.shape}"
        )

    ys, xs = np.where(alpha_source > 0.05)
    if xs.size == 0:
        raise ValueError("The alpha mask contains no foreground pixels above the 0.05 threshold.")

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    box_width = x_max - x_min + 1
    box_height = y_max - y_min + 1
    margin = int(np.ceil(max(box_width, box_height) * 0.10))
    crop_side = max(box_width, box_height) + 2 * margin
    center_x = (x_min + x_max + 1) / 2
    center_y = (y_min + y_max + 1) / 2
    crop_x0 = int(np.floor(center_x - crop_side / 2))
    crop_y0 = int(np.floor(center_y - crop_side / 2))
    crop_x1 = crop_x0 + crop_side
    crop_y1 = crop_y0 + crop_side

    source_x0, source_y0 = max(0, crop_x0), max(0, crop_y0)
    source_x1, source_y1 = min(width, crop_x1), min(height, crop_y1)
    pad_left, pad_top = source_x0 - crop_x0, source_y0 - crop_y0
    pad_right, pad_bottom = crop_x1 - source_x1, crop_y1 - source_y1

    rgb_square = square_crop_with_padding(rgb_source, 128)
    alpha_square = square_crop_with_padding(alpha_source, 0.0)
    depth_square = square_crop_with_padding(depth_source, 0.0)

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

    k = 4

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
    print(color_centers)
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



def main():
    print("fetching")
    data = fetch_inaturalist_data()
    for taxon in data:
        print(taxon)
        for index, image in enumerate(data[taxon], start=1):
            print("removing bg")
            image_no_bg = remove_background(image)
            print("depth")
            depth_map = estimate_depth(image_no_bg)
            crop_rgb, crop_alpha, crop_depth = crop_images(image, image_no_bg, depth_map)
            blended_image = sobel(crop_rgb, crop_depth, crop_alpha)
            clustered_image = kmeans_clustering(blended_image, crop_alpha)
            output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/animals"))
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            output_path = os.path.join(output_dir, f"{taxon}_{index}.png")
            Image.fromarray(clustered_image).save(output_path)
            


            # for i, (crop, name) in enumerate(zip([crop_rgb, crop_alpha, crop_depth], ["rgb", "alpha", "depth"])):
            #     output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/misc"))
            #     os.makedirs(output_dir, exist_ok=True)
            #     output_path = os.path.join(output_dir, f"{taxon}_{index}_{name}.png")
            #     if name == "alpha":
            #         crop_image = Image.fromarray((crop * 255).astype(np.uint8))
            #     else:
            #         crop_image = Image.fromarray(crop.astype(np.uint8))
            #     crop_image.save(output_path)
            #     print(f"saved {output_path}")
  



main()



# # Show the normalized depth map.
# cv2.imshow('Depth', depth_vis)

# # Wait for a key press before closing the preview window.
# cv2.waitKey(0)

# # Close all OpenCV windows.
# cv2.destroyAllWindows()
