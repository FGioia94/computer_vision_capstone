"""Build the paired dataset: real animal photos and the playblast-like version of each one.

request_images downloads the photos from iNaturalist into data/initial. For each photo, create_dataset saves
in data/ four aligned 512x512 images: alphas (mask), depths, rgbsquare (real photo on gray, the target)
and clustered (shaded and reduced to 12 colours, the condition of the ControlNet).
"""


def request_images(amount):
    import requests
    from io import BytesIO
    from PIL import Image
    import random
    import os

    url = "https://" + "api.inaturalist.org" + "/v1/observations"

    params = {
        "taxon_id": 1,
        "captive": "true",  # Captive animals only (often closer and more visible)
        "photos": "true",
        "order_by": "random",
        "per_page": amount,
        "locale": "en",
        "cache-buster": random.randint(1,100000),
    }
    headers = {"User-Agent": "ComputerVisionCapstone/1.0"}

    response = requests.get(url, params=params, headers=headers)

    if response.status_code == 200:
        data = response.json()

        if data["results"]:
            print(data)
            for i, observation in enumerate(data.get("results", []), start=1):
                taxon = observation.get("taxon", {})

                scientific_name = taxon.get("name", "Unknown")
                common_name = taxon.get("preferred_common_name", "No common name")

                print(f"Common name: {common_name.capitalize()}")
                print(f"Scientific name: {scientific_name}")

                default_photo = taxon.get("default_photo")
                if default_photo and default_photo.get("medium_url"):
                    # The default photo of a species is chosen by the community: usually one animal, sharp and well visible.
                    photo_url = default_photo["medium_url"].replace("medium", "large")
                    img_response = requests.get(photo_url, headers=headers)
                    if img_response.status_code == 200:
                        img = Image.open(BytesIO(img_response.content))
                        name = f"{taxon["iconic_taxon_name"]}__{scientific_name}__{common_name}.png"
                        if not name in os.listdir("../../data/initial/"):
                            img.save(f"../../data/initial/{name}")


def create_dataset():
    from rembg import remove
    import cv2
    import numpy as np
    import os
    # Import the generic Hugging Face classes for image preprocessing and depth estimation.
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from PIL import Image

    initial_images = os.listdir("../../data/initial")

    # Load the image processor configuration for Depth Anything V2 Small.
    processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    # Load the pretrained depth model weights.
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    # Move the model to GPU for faster inference.
    model.to("cuda")
    # Switch to evaluation mode (disables training-specific behavior like dropout).
    model.eval()

    amount = len(initial_images)

    for i in range(amount):
        name = initial_images[i].replace(".png", "")
        print(name)
        alpha_name = name + "__alpha.png"
        depth_name = name + "__depth.png"
        clustered_name = name + "__clustered.png"
        rgbsquare_name = name + "__rgbsquare.png"

        # Skip animals that already have an output, so the script can be restarted.
        if alpha_name in os.listdir("../../data/alphas") \
            or depth_name in os.listdir("../../data/depths") \
            or depth_name in os.listdir("../../data/clustered")\
            or rgbsquare_name in os.listdir("../../data/rgbsquare") :
            continue

        with Image.open(f"../../data/initial/{initial_images[i]}") as f:
            img = f.convert("RGB")
        # Remove the background from the image
        # Salient object segmentation (U2-Net, through rembg): returns the photo with an alpha mask of the subject.
        image_no_bg = remove(img)
        pic = np.array(img.getdata()).reshape(img.size[1], img.size[0], 3)
        
        # Preprocess img into model-ready tensors and move them to GPU.
        # Monocular depth estimation: the network guesses the distance of every pixel from a single photo.
        # The result is relative (near / far), not in metres.
        inputs = processor(images=pic, return_tensors="pt").to("cuda")
        
        # Run a forward pass to predict depth.
        outputs = model.forward(**inputs)

        # Extract depth tensor, detach from graph, remove singleton dims, move to CPU, convert to NumPy.
        predicted_depth = outputs.predicted_depth.detach().squeeze().cpu().numpy()

        # Resize the predicted depth map to match the input photo.
        depth = cv2.resize(
            predicted_depth,
            (pic.shape[1], pic.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

        # Normalize the relative depth values to 8-bit grayscale for saving and display.
        depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Crop the photo, alpha mask, and raw depth using the same subject-centered square.
        rgb_source = np.asarray(img.convert("RGB"))
        alpha_source = np.asarray(image_no_bg.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
        depth_source = np.asarray(depth, dtype=np.float32)

        height, width = alpha_source.shape
        if rgb_source.shape[:2] != (height, width) or depth_source.shape != (height, width):
            raise ValueError(
                f"Photo, alpha, and depth must align: {rgb_source.shape[:2]}, "
                f"{alpha_source.shape}, {depth_source.shape}"
            )

        # Bounding box of the subject. The low threshold ignores the noise of the mask but keeps soft fur edges.
        ys, xs = np.where(alpha_source > 0.05)
        if xs.size == 0:
            raise ValueError("The alpha mask contains no foreground pixels above the 0.05 threshold.")

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        box_width = x_max - x_min + 1
        box_height = y_max - y_min + 1
        # 10% margin on every side, so the animal has a similar size in all images.
        margin = int(np.ceil(max(box_width, box_height) * 0.10))
        crop_side = max(box_width, box_height) + 2 * margin
        center_x = (x_min + x_max + 1) / 2
        center_y = (y_min + y_max + 1) / 2
        crop_x0 = int(np.floor(center_x - crop_side / 2))
        crop_y0 = int(np.floor(center_y - crop_side / 2))
        crop_x1 = crop_x0 + crop_side
        crop_y1 = crop_y0 + crop_side

        # The square can go outside the photo: crop the valid part, then pad what is missing.
        source_x0, source_y0 = max(0, crop_x0), max(0, crop_y0)
        source_x1, source_y1 = min(width, crop_x1), min(height, crop_y1)
        pad_left, pad_top = source_x0 - crop_x0, source_y0 - crop_y0
        pad_right, pad_bottom = crop_x1 - source_x1, crop_y1 - source_y1

        def square_crop_with_padding(array, fill_value):
            cropped = array[source_y0:source_y1, source_x0:source_x1]
            padding = ((pad_top, pad_bottom), (pad_left, pad_right))
            if cropped.ndim == 3:
                padding += ((0, 0),)
            return np.pad(cropped, padding, mode="constant", constant_values=fill_value)

        rgb_square = square_crop_with_padding(rgb_source, 128)
        alpha_square = square_crop_with_padding(alpha_source, 0.0)
        depth_square = square_crop_with_padding(depth_source, 0.0)

        crop_rgb_512 = cv2.resize(rgb_square, (512, 512), interpolation=cv2.INTER_AREA)
        crop_alpha_512 = cv2.resize(alpha_square, (512, 512), interpolation=cv2.INTER_LINEAR).clip(0, 1)
        crop_depth_512 = cv2.resize(depth_square, (512, 512), interpolation=cv2.INTER_LINEAR)
        crop_depth_masked_512 = crop_depth_512 * (crop_alpha_512 > 0.05)

        threshold = 0.05
        crop_depth_masked_512 = crop_depth_512 * (crop_alpha_512 > threshold)
        # Percentiles instead of min and max: a few extreme depth values would flatten all the others.
        _2_percentile_depth = np.percentile(crop_depth_masked_512[crop_alpha_512 > threshold], 2)
        _98_percentile_depth = np.percentile(crop_depth_masked_512[crop_alpha_512 > threshold], 98)
        normalized_depth = np.clip((crop_depth_masked_512 - _2_percentile_depth) / (_98_percentile_depth - _2_percentile_depth), 0, 1)

        # applying Sobel filters to compute surface normals from the normalized depth map. 
        # The Sobel operator calculates the gradient of the image intensity, which can be used 
        # to estimate the orientation of surfaces in 3D space.
        sobelx = cv2.Sobel(normalized_depth, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(normalized_depth, cv2.CV_64F, 0, 1, ksize=5)

        # stacking the negative gradients along with a constant channel of ones to form a 3D normal vector for each pixel.
        normal = np.dstack((-sobelx, -sobely, np.ones_like(normalized_depth)))
        normalized_normal = (normal - normal.min()) / (normal.max() - normal.min())

        light_source = np.array([0.9, 0.1, 1])  # Light from the camera side, shifted along the image x axis
        # Normalize the light source vector
        light_source = light_source / np.linalg.norm(light_source)

        # Lambert law: diffuse light = cosine of the angle between surface normal and light = dot product.
        # Photos already contain their own light: this adds a simple shading like the one of a 3D playblast.
        lambert_diffuse_scalar_product = normalized_normal @ light_source
        lambert_diffuse_scalar_product.min(), lambert_diffuse_scalar_product.max()
        lambert_diffuse_scalar_product_clamped = np.clip(lambert_diffuse_scalar_product, 0, 1)
        lambert_diffuse_scalar_product_clamped_masked = lambert_diffuse_scalar_product_clamped * (crop_alpha_512 > threshold)

        # 0.6 amount of directional light and 0.4 amount of ambient light.
        lambert = (lambert_diffuse_scalar_product_clamped_masked * 0.6) +  0.4

        decimal_crop_rgb_512 = (crop_rgb_512 / 255.0).astype(np.float32)
        # multiplying the RGB values of the cropped image with the Lambertian shading values to produce a final shaded image that combines both color and depth information.
        # newaxis is used to add an extra dimension to the Lambertian shading array so that it can be broadcasted correctly across the RGB channels of the image.
        # otherwise, the Lambertian shading is a 2D array (height x width), while the RGB image is a 3D array (height x width x 3). By adding a new axis, we make the Lambertian shading a 3D array (height x width x 1), allowing it to be multiplied element-wise with the RGB image.
        rgb_lambert = decimal_crop_rgb_512 * lambert.astype(np.float32)[..., np.newaxis]

        grey_background = np.full(crop_rgb_512.shape, 0.5, dtype=np.float32)
        alpha_float = crop_alpha_512.astype(np.float32)
        inverted_alpha = 1.0 - alpha_float

        blended_image_float = (
            grey_background * inverted_alpha[..., np.newaxis]
            + rgb_lambert * alpha_float[..., np.newaxis]
        ).clip(0, 1)
        blended_image = (blended_image_float * 255.0).astype(np.uint8)

        # conversion from RGB to LAB for K means clustering
        # Convert from RGB to LAB.
        lab_full = cv2.cvtColor(blended_image, cv2.COLOR_RGB2LAB).astype(np.float32)

        mask = crop_alpha_512 > 0.05
        # Select only foreground LAB pixels, producing shape (N, 3).
        masked_lab = lab_full[mask]

        k = 12

        # clustering with K-means is a common technique for color quantization, where the goal is to reduce the number of colors in an image while 
        # preserving its visual appearance. By converting the RGB image to the LAB color space, we can perform clustering based on perceptual 
        # differences in color, which often yields better results than clustering in the RGB space.
        # LAB space is designed to be more perceptually uniform, meaning that the Euclidean distance between colors in this space 
        # corresponds more closely to human perception of color differences. This makes it a better choice for clustering tasks where we want to group similar colors together.


        # 12 flat colours remove the fine texture (fur, scales) and keep shapes and colour areas, like a playblast.
        # The ControlNet learns to put the texture back. 10 random starts, the most compact clustering is kept.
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

        # Every pixel takes the mean colour of its cluster.
        color_centers = kmeans[2].astype(np.uint8)
        color_centers.shape
        clustered_image = np.zeros_like(lab_full, dtype=np.uint8)
        for i in range(k):
            cluster_pixels = mask & (labeled_image == i)
            clustered_image[cluster_pixels] = color_centers[i]

        rgb_clustered_image = cv2.cvtColor(clustered_image, cv2.COLOR_LAB2RGB)
        alpha_float = crop_alpha_512.astype(np.float32)[..., np.newaxis]
        grey_background = np.full(rgb_clustered_image.shape, 128, dtype=np.float32)
        clustered_composite = (
            rgb_clustered_image.astype(np.float32) * alpha_float
            + grey_background * (1.0 - alpha_float)
        ).clip(0, 255).astype(np.uint8)

        clustered_image = Image.fromarray(clustered_composite)
        clustered_image.save(f"../../data/clustered/{clustered_name}")
        
        depth_uint8 = cv2.normalize(crop_depth_masked_512, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_image = Image.fromarray(depth_uint8)
        depth_image.save(f"../../data/depths/{depth_name}")
        
        alpha_uint8 = (crop_alpha_512 * 255.0).clip(0, 255).astype(np.uint8)
        alpha_image = Image.fromarray(alpha_uint8)
        alpha_image.save(f"../../data/alphas/{alpha_name}")
        
        # rgb_uint8 = (crop_rgb_512 * 255.0).clip(0, 255).astype(np.uint8)
        # Training target: the original photo, same crop and gray background as its clustered version.
        # The two images are pixel aligned, which is what a ControlNet needs.
        rgb_composite = (
                crop_rgb_512 * alpha_float
                + grey_background * (1.0 - alpha_float)
            ).clip(0, 255).astype(np.uint8)
        rgbsquare_image = Image.fromarray(rgb_composite)
        rgbsquare_image.save(f"../../data/rgbsquare/{rgbsquare_name}")





        