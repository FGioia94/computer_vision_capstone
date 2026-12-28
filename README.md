# From 3D Playblast to Photorealistic Animal

Final project for the *Introduction to Computer Vision* course.

A *playblast* is the quick viewport preview a 3D artist makes of a model: it has flat materials, simple lighting and no realistic fur, feathers or scales. This project turns the playblast of an animal into a photorealistic image, and keeps the shape, pose and main colours of the model.


The system combines Stable Diffusion 1.5 with a ControlNet fine-tuned on a small dataset built for this project, a classifier that decides when to generate again, and a post-processing step based on OpenCV.

**Technical report:** [`report/technical_analysis.pdf`](report/technical_analysis.pdf)

## Motivation

I chose this project because I own [Moonshot CGI](https://www.moonshotcgi.com), a company that makes CGI animals.

## Pipeline

```
playblast (RGBA PNG)
   │
   ├─ 1. Preprocessing      crop around the animal, grey background, 512×512, alpha mask
   ├─ 2. Generation         Stable Diffusion 1.5 img2img + fine-tuned ControlNet
   ├─ 3. Quality check      MobileNetV2 classifier; up to 4 attempts, the best one is kept
   └─ 4. Post-processing    mask cleaning, colour correction, soft edge, back to the original frame
   │
photorealistic image (same size and position as the input)
```

1. **Preprocessing.** The alpha channel gives the bounding box of the animal. The image is composited on neutral grey, cropped to a square with a 10% margin and resized to 512×512.
2. **Generation.** The same crop is both the starting image of img2img, which preserves the colours, and the ControlNet condition, which preserves shape and markings. Each attempt uses 30 scheduler steps, a ControlNet weight of 0.65 and a negative prompt against drawings and flat colours.
3. **Quality check.** A binary classifier (real photo or generated image) scores each result. If the score is not above 0.7, the pipeline tries again with another seed and, from the third attempt, a higher `strength`:

   | Attempt | Seed | Strength | Guidance scale |
   |---|---|---|---|
   | 1 | 42 | 0.6 | 7.0 |
   | 2 | 43 | 0.6 | 7.0 |
   | 3 | 44 | 0.7 | 6.0 |
   | 4 | 45 | 0.8 | 6.0 |

4. **Post-processing.** Morphological closing and opening clean the mask. A partial colour transfer, based on Reinhard et al. (2001), moves the LAB channels A and B 40% of the way towards the playblast, inside the mask only. The edge is softened and the animal is pasted back at its original size and position with Lanczos resampling.

### Models

| Component | Model | Role | Trained in this project |
|---|---|---|---|
| Generator | Stable Diffusion 1.5 | image generation | no |
| Condition | ControlNet v1.1 depth | shape and markings | **fine-tuned** for 800 steps on 297 image pairs |
| Classifier | MobileNetV2 (ImageNet) | real/generated score | **new final layer** trained on 524 images |
| Depth | Depth Anything V2 Small | shading of the simulated playblasts (dataset only) | no |
| Background removal | rembg | animal masks (dataset only) | no |

### Training data

Real photos and matching playblasts do not exist, so the playblasts are simulated from the photos. For 367 animal photos from iNaturalist, the background is removed, depth is estimated, a simple Lambert shading is applied, and the colours are reduced to 12 with k-means in LAB space. ControlNet learns to go from the simulated playblast to the photo.

The split is 297 training, 39 validation and 31 test images. Animals of the same genus always stay in the same group ([`data/splits.json`](data/splits.json)).

## Setup

Tested with Python 3.13.3 on Windows and an NVIDIA RTX 5070. An NVIDIA GPU with CUDA is required, and git must be installed.

```powershell
git clone https://github.com/FGioia94/computer_vision_capstone.git
cd computer_vision_capstone
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**ControlNet weights (1.45 GB).** They are too large for GitHub. Download them from the [models folder on Google Drive](https://drive.google.com/drive/folders/156PbiSFOzRo_PqICvEhqlUfv8y1MSGEg?usp=sharing) (`animal_controlnet_kmeans12_v5`) and place these two files here:

```
models/animal_controlnet_kmeans12_v5/
├── config.json
└── diffusion_pytorch_model.safetensors
```

The classifier is already in the repository. Stable Diffusion 1.5 is downloaded from Hugging Face on the first run.

## Usage

**One image.** From the project folder, this runs the pipeline on the example sheep and opens the result:

```powershell
python src/pipeline.py
```

To use your own render, a PNG with a transparent background, run this from the `src` folder:

```python
from pipeline import generate

base, final = generate("A photorealistic image of a wolf", "path/to/playblast.png")
final.save("result.png")
```

`base` is the raw 512×512 generation, `final` is the image after post-processing.

**All the test playblasts.** Results are saved in `data/rendered/<animal>/`:

```powershell
python src/evaluate_on_test_playblasts.py
```

### Reproducing training and evaluation

These steps need the photo dataset, which is not in the repository. Download it from the [data folder on Google Drive](https://drive.google.com/drive/folders/1wDFH1z_wAiensuWPU_0c1q1l14eFazHk?usp=sharing) and copy its folders into `data/`, except `test`: the repository already has the 9 animals used in the evaluation.

| Step | File |
|---|---|
| Download photos and build the dataset | `src/dataset/create_dataset.py` |
| Fine-tune ControlNet | `src/train/train.ipynb` |
| Generate the "generated" class for the classifier | `src/dataset/generate_ai_renders.ipynb` |
| Train and evaluate the classifier ([training notebook on Google Colab](https://colab.research.google.com/drive/1rUnTUzhcCAwS_D3m_S9JJdO5lj7SXQnI?usp=sharing)) | `src/models_notebooks/playblast_render_binary_classification.ipynb` |
| Run the pipeline on the 31 test animals | `src/evaluate_on_test_split.py` |
| Compute FID and KID | `src/compute_fid.py` |
| Compare the pipeline with simpler methods | `src/compare_methods.py` |
| Collect authors and licences of the photos | `src/dataset/photo_credits.py` |

ControlNet training also needs the diffusers source code, at the same commit as `requirements.txt`:

```powershell
git clone https://github.com/huggingface/diffusers.git external/diffusers
git -C external/diffusers checkout e4de37173a69081565cd9f93feb7861351122423
```

`train.ipynb` contains absolute paths: change them to match your folder.

## Results

**Generation, on 97 playblasts of 9 animals** (main use case), compared with 336 real photos. Lower is better:

| | FID | KID |
|---|---|---|
| Input playblasts | 180.1 | 0.040 ± 0.004 |
| Pipeline output | **167.3** | **0.024 ± 0.003** |

**Generation, on 30 test animals** never seen by ControlNet, compared with the same photos:

| | FID | KID |
|---|---|---|
| Real photos of the test animals | 166.6 | 0.002 ± 0.002 |
| Input (simulated playblasts) | 176.5 | 0.006 ± 0.003 |
| Pipeline output | **161.9** | 0.005 ± 0.003 |

On the playblasts, both metrics move towards the real photos. On the 30 test animals, FID improves but the KID difference is within its uncertainty. If the reference is instead the exact photos the inputs were made from, FID gets worse (45.5 to 88.8), because the inputs keep the pose, colours and shadows of those photos.

**Comparison with simpler methods**, on 92 playblasts and 29 test animals (the cases where no method was blocked by the safety filter). LPIPS is the distance from the real photo of the same animal, so it measures fidelity. Lower is better:

| Method | Playblasts: FID | Playblasts: KID | Test animals: LPIPS |
|---|---|---|---|
| Stable Diffusion 1.5 only | **168.1** | 0.028 ± 0.003 | 0.101 |
| Standard depth ControlNet | 168.3 | 0.030 ± 0.003 | 0.085 |
| Fine-tuned ControlNet, one attempt | 172.9 | 0.025 ± 0.003 | **0.063** |
| Full pipeline | 169.3 | **0.023 ± 0.003** | 0.065 |

The fine-tuned ControlNet is closer to the original animal than the standard one in all 29 cases. FID and KID do not show a clear winner in realism. The retry replaced the 4 first attempts, out of 127, that the safety filter had blocked by mistake.

**Classifier, on 110 test images:** accuracy 84.5%, AUC 0.88. With the same grey background behind every animal, they fall to 57.3% and 0.60 (see Limitations). A CNN trained from scratch does better: 99.7% on the original images, and 71.8% when it is trained and tested with equal backgrounds, against 53.0% for transfer learning (means of three runs).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Generated | 0.91 | 0.76 | 0.83 |
| Real photo | 0.80 | 0.93 | 0.86 |

### Limitations

- The samples are small, so FID and KID are indicative. The 97 playblasts are several views of only 9 animals.
- Fine details are invented by the model and may not match the species. Some colours shift, for example in the tricolor poison frog.
- The classifier relies mostly on a small difference in the background grey between real and generated training images. It does not measure realism, so its score is not used as a measure of generation quality.
- The photo and the generated image of the same animal can fall on different sides of the classifier split.

The report discusses these points and the ethical aspects in more detail.

## Repository structure

```
├── data/
│   ├── splits.json              train, validation and test animals
│   └── test/                    3D playblasts used as input
├── models/                      classifier (ControlNet weights go here)
├── report/                      technical report, photo credits
├── src/
│   ├── pipeline.py              the complete pipeline
│   ├── evaluate_on_test_playblasts.py
│   ├── evaluate_on_test_split.py
│   ├── compute_fid.py           FID and KID
│   ├── compare_methods.py       comparison with simpler methods
│   ├── dataset/                 dataset creation
│   ├── train/                   ControlNet fine-tuning
│   └── models_notebooks/        baseline and classifier
└── requirements.txt
```

## Credits and licences

- [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CreativeML OpenRAIL-M)
- [ControlNet v1.1, depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) (OpenRAIL)
- [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache 2.0)
- [diffusers](https://github.com/huggingface/diffusers) (Apache 2.0), [rembg](https://github.com/danielgatis/rembg) (MIT)
- Photos from [iNaturalist](https://www.inaturalist.org/). See [Photo credits](#photo-credits).
- The 3D models shown in the test playblasts belong to [Moonshot CGI](https://www.moonshotcgi.com).

### Photo credits

All the 367 photos of the dataset come from iNaturalist. Each photo belongs to its author and keeps its own licence. Author, licence and link for each one are in [`report/photo_credits.csv`](report/photo_credits.csv), collected with `src/dataset/photo_credits.py`. The script found 366 photos again on iNaturalist; one (`Gulo gulo`, wolverine) stayed unverified.

| Licence | Photos |
|---|---|
| CC BY-NC | 164 |
| All rights reserved | 87 |
| CC BY | 40 |
| CC BY-NC-SA | 25 |
| CC BY-SA | 23 |
| CC BY-NC-ND | 14 |
| CC0 | 8 |
| CC BY-ND | 2 |
| Public domain | 2 |
| GFDL | 1 |
| Unverified | 1 |

The photos were downloaded before this check, without filtering by licence. Photos with all rights reserved, no derivatives (ND) or no verified licence are not shown in the report. The nine photos shown there are CC BY or CC BY-NC, and their authors are credited on its last page.

## Author

Francesco Gioia
