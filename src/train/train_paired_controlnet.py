"""Fine-tune a ControlNet on our image pairs: clustered image (condition) -> real photo (target).

Stable Diffusion stays frozen, only the ControlNet weights are trained.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image, Value


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = PROJECT_ROOT / "data" / "rgbsquare"
CONDITIONING_DIR = PROJECT_ROOT / "data" / "clustered"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
SPLIT_SEED = 42
DIFFUSERS_TRAINER = (
    PROJECT_ROOT
    / "external"
    / "diffusers"
    / "examples"
    / "controlnet"
    / "train_controlnet.py"
)
DATASET_SENTINEL = "paired_animal_manifest"


def get_split(scientific_name):
    # Hashing the genus keeps related animals together and never reshuffles.
    # Similar species in both train and test would make the test too easy (data leakage).
    genus = scientific_name.split()[0]
    bucket = int(hashlib.sha256(f"{SPLIT_SEED}{genus}".encode()).hexdigest(), 16) % 10
    return {0: "validation", 1: "test"}.get(bucket, "train")


def load_manifest_dataset():
    rows = []
    splits = {"train": [], "validation": [], "test": []}
    for target in sorted(TARGET_DIR.glob("*__rgbsquare.png")):
        name = target.stem.removesuffix("__rgbsquare")
        _, scientific_name, common_name = name.split("__")
        # Only the training animals are used here: validation and test ones are just written in splits.json.
        split = get_split(scientific_name)
        splits[split].append(name)
        if split != "train":
            continue
        species = scientific_name if common_name == "No common name" else common_name
        rows.append(
            {
                "species": species,
                # A pair: the real photo to learn, and the flat-colour version that guides the generation
                "target": target,
                "playblast": CONDITIONING_DIR / f"{name}__clustered.png",
            }
        )
    if not rows:
        raise ValueError(f"No training images found in {TARGET_DIR}.")
    SPLITS_PATH.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    print({split: len(names) for split, names in splits.items()})

    targets = []
    conditioning_images = []
    captions = []
    for row in rows:
        target_path = (PROJECT_ROOT / row["target"]).resolve()
        conditioning_path = (PROJECT_ROOT / row["playblast"]).resolve()
        for path in (target_path, conditioning_path):
            if not path.is_file():
                raise FileNotFoundError(f"Dataset image does not exist: {path}")

        targets.append({"path": str(target_path)})
        conditioning_images.append({"path": str(conditioning_path)})
        captions.append(
            f"a photorealistic wildlife photograph of {row['species']}"
        )

    dataset = Dataset.from_dict(
        {
            "image": targets,
            "conditioning_image": conditioning_images,
            "text": captions,
        },
        features=Features(
            {
                "image": Image(),
                "conditioning_image": Image(),
                "text": Value("string"),
            }
        ),
    )
    return DatasetDict({"train": dataset})


# Reuse the official Diffusers training script and replace only its dataset loading,
# so the training loop is the standard, tested one.
def load_diffusers_trainer():
    if not DIFFUSERS_TRAINER.is_file():
        raise FileNotFoundError(f"Diffusers ControlNet trainer not found: {DIFFUSERS_TRAINER}")

    spec = importlib.util.spec_from_file_location(
        "diffusers_train_controlnet", DIFFUSERS_TRAINER
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Diffusers trainer: {DIFFUSERS_TRAINER}")

    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    original_load_dataset = trainer.load_dataset

    def load_dataset_with_pairs(dataset_name, *args, **kwargs):
        if dataset_name == DATASET_SENTINEL:
            return load_manifest_dataset()
        return original_load_dataset(dataset_name, *args, **kwargs)

    trainer.load_dataset = load_dataset_with_pairs
    return trainer


def main():
    arguments = sys.argv[1:]
    if "--check-data" in arguments:
        if len(arguments) != 1:
            raise ValueError("--check-data cannot be combined with training options.")
        dataset = load_manifest_dataset()["train"]
        sample = dataset[0]
        print(f"Training pairs: {len(dataset)}")
        print(f"Condition image: {sample['conditioning_image'].size}")
        print(f"Target image: {sample['image'].size}")
        print(f"Caption: {sample['text']}")
        return

    if any(arg == "--dataset_name" or arg.startswith("--dataset_name=") for arg in arguments):
        raise ValueError("Use the paired manifest dataset; do not pass --dataset_name.")

    if not any(arg == "--train_data_dir" or arg.startswith("--train_data_dir=") for arg in arguments):
        arguments.append(f"--train_data_dir={DATASET_SENTINEL}")
    elif not any(
        arg == f"--train_data_dir={DATASET_SENTINEL}"
        for arg in arguments
    ):
        raise ValueError(
            f"--train_data_dir must be {DATASET_SENTINEL!r} so the paired manifest is used."
        )

    trainer = load_diffusers_trainer()
    sys.argv = [str(DIFFUSERS_TRAINER), *arguments]
    trainer.main(trainer.parse_args())


if __name__ == "__main__":
    main()
