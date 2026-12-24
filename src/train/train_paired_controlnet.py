import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image, Value


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "lora" / "dataset" / "splits.jsonl"
DIFFUSERS_TRAINER = (
    PROJECT_ROOT
    / "external"
    / "diffusers"
    / "examples"
    / "controlnet"
    / "train_controlnet.py"
)
DATASET_SENTINEL = "paired_animal_manifest"


def load_manifest_dataset():
    rows = [
        json.loads(line)
        for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No paired records found in {MANIFEST_PATH}.")
    print(
        "Using all paired records, including the original test split: "
        f"{dict(Counter(row['split'] for row in rows))}"
    )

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
