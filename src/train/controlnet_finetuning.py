"""ControlNet fine-tuning on the paired dataset, with a held-out validation loss.

Unlike ``train_paired_controlnet.py``, which feeds every record to the Diffusers
example script, this module trains on the ``train`` split only, so that the
``validation`` and ``test`` splits stay usable for checkpoint selection and for
the final evaluation.
"""

import gc
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "lora" / "dataset" / "splits.jsonl"
SPLITS = ("train", "validation", "test")


@dataclass
class FineTuneConfig:
    output_dir: str
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    controlnet_model: str = "lllyasviel/control_v11f1p_sd15_depth"
    max_steps: int = 800
    checkpoint_every: int = 200
    batch_size: int = 1
    gradient_accumulation: int = 4
    learning_rate: float = 1e-5
    warmup_steps: int = 50
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    # Share of captions replaced by "", so the model also learns the
    # unconditional branch used by classifier-free guidance.
    empty_prompt_rate: float = 0.1
    horizontal_flip: bool = True
    # The validation loss is always measured at these timesteps, with fixed noise.
    validation_timesteps: tuple[int, ...] = (50, 200, 400, 600, 800, 950)
    seed: int = 42


def make_caption(species: str) -> str:
    return f"a photorealistic wildlife photograph of {species}"


def load_records(manifest_path=MANIFEST_PATH, project_root=PROJECT_ROOT) -> pd.DataFrame:
    """Read the manifest and resolve every image that belongs to a pair."""
    rows = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        playblast = Path(project_root) / row["playblast"]
        stem = playblast.name.removesuffix("_clustered.png")
        rows.append(
            {
                "id": stem,
                "split": row["split"],
                "taxon": row["taxon"],
                "species": row["species"],
                "caption": make_caption(row["species"]),
                "target": Path(project_root) / row["target"],
                "playblast": playblast,
                "alpha": playblast.with_name(f"{stem}_alpha.png"),
                "depth": playblast.with_name(f"{stem}_depth.png"),
            }
        )
    if not rows:
        raise ValueError(f"No paired records found in {manifest_path}.")

    records = pd.DataFrame(rows)
    missing = [
        path
        for column in ("target", "playblast", "alpha", "depth")
        for path in records[column]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} dataset images are missing, for example {missing[0]}. "
            "Generate them with src/syntetic_data/create_animals_dataset.py."
        )
    if records["id"].duplicated().any():
        raise ValueError("The same observation appears more than once in the manifest.")
    return records


def pick_device_and_dtype():
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32
    supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.device("cuda"), torch.bfloat16 if supports_bf16 else torch.float16


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _image_tensor(path) -> torch.Tensor:
    """Load an RGB image as a uint8 tensor (3, H, W)."""
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def _encode_records(records, flips, vae, tokenizer, text_encoder, device):
    """Encode images and captions once, so VAE and text encoder can be released."""

    def encode_text(text):
        tokens = tokenizer(
            text,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return text_encoder(tokens.input_ids.to(device))[0][0].float().cpu()

    samples = []
    with torch.no_grad():
        empty_text = encode_text("")
        for row in tqdm(records.itertuples(), total=len(records), desc="Encoding"):
            target, condition = _image_tensor(row.target), _image_tensor(row.playblast)
            text = encode_text(row.caption)
            for flip in flips:
                pixels = target.flip(-1) if flip else target
                pixels = pixels[None].to(device, vae.dtype) / 127.5 - 1
                posterior = vae.encode(pixels).latent_dist
                samples.append(
                    {
                        "mean": posterior.mean[0].float().cpu(),
                        "std": posterior.std[0].float().cpu(),
                        "condition": condition.flip(-1) if flip else condition,
                        "text": text,
                    }
                )
    return samples, empty_text


def _denoising_loss(
    controlnet, unet, scheduler, latents, condition, text, noise, timesteps, dtype
):
    """Per-sample MSE between the predicted and the true denoising target."""
    device = latents.device
    noisy = scheduler.add_noise(latents, noise, timesteps)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        down, middle = controlnet(
            noisy,
            timesteps,
            encoder_hidden_states=text,
            controlnet_cond=condition,
            return_dict=False,
        )
        prediction = unet(
            noisy,
            timesteps,
            encoder_hidden_states=text,
            down_block_additional_residuals=down,
            mid_block_additional_residual=middle,
            return_dict=False,
        )[0]
    if scheduler.config.prediction_type == "v_prediction":
        target = scheduler.get_velocity(latents, noise, timesteps)
    else:
        target = noise
    return F.mse_loss(prediction.float(), target.float(), reduction="none").mean((1, 2, 3))


@torch.no_grad()
def _validation_loss(controlnet, unet, scheduler, samples, config, scaling, device, dtype):
    """Loss at fixed timesteps and fixed noise: only the ControlNet weights change."""
    generator = torch.Generator().manual_seed(config.seed)
    losses = {timestep: [] for timestep in config.validation_timesteps}
    for sample in samples:
        latents = (sample["mean"] * scaling)[None].to(device)
        condition = sample["condition"][None].to(device).float() / 255
        text = sample["text"][None].to(device)
        for timestep in config.validation_timesteps:
            noise = torch.randn(latents.shape, generator=generator).to(device)
            loss = _denoising_loss(
                controlnet, unet, scheduler, latents, condition, text, noise,
                torch.tensor([timestep], device=device), dtype,
            )
            losses[timestep].append(loss.item())
    return {timestep: float(np.mean(values)) for timestep, values in losses.items()}


def checkpoint_paths(output_dir) -> dict[int, Path]:
    """Saved ControlNet weights by training step."""
    found = {
        int(path.name.split("-")[1]): path / "controlnet"
        for path in Path(output_dir).glob("checkpoint-*")
        if (path / "controlnet" / "config.json").is_file()
    }
    return dict(sorted(found.items()))


def load_history(output_dir):
    output_dir = Path(output_dir)
    return (
        pd.read_csv(output_dir / "train_log.csv"),
        pd.read_csv(output_dir / "validation_log.csv"),
    )


def train(config: FineTuneConfig, records: pd.DataFrame):
    """Fine-tune the ControlNet and return the (training, validation) logs.

    A finished run with the same configuration and the same data is loaded from
    disk instead of being trained again.
    """
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDPMScheduler,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    output_dir = Path(config.output_dir)
    train_records = records[records["split"] == "train"]
    validation_records = records[records["split"] == "validation"]
    if train_records.empty or validation_records.empty:
        raise ValueError("Both the train and the validation split must contain images.")

    run_description = json.loads(
        json.dumps(
            {
                "config": asdict(config),
                "train_ids": sorted(train_records["id"]),
                "validation_ids": sorted(validation_records["id"]),
            }
        )
    )
    description_path = output_dir / "run.json"
    if description_path.is_file():
        previous = json.loads(description_path.read_text(encoding="utf-8"))
        if previous != run_description:
            raise ValueError(
                f"{output_dir} holds a run with other settings or other data. "
                "Choose a new run name to keep both."
            )
        print(f"Run already completed, loading it from {output_dir}")
        return load_history(output_dir)
    if checkpoint_paths(output_dir):
        raise ValueError(
            f"{output_dir} holds checkpoints of an unfinished or unrelated run. "
            "Choose a new run name, or delete that folder."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device, dtype = pick_device_and_dtype()
    print(f"Training on {device} ({dtype}), {len(train_records)} training pairs")

    tokenizer = CLIPTokenizer.from_pretrained(config.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        config.base_model, subfolder="text_encoder"
    ).to(device)
    # The VAE stays in float32: SD 1.5 can overflow in half precision.
    vae = AutoencoderKL.from_pretrained(config.base_model, subfolder="vae").to(
        device, torch.float32
    )
    flips = (False, True) if config.horizontal_flip else (False,)
    train_samples, empty_text = _encode_records(
        train_records, flips, vae, tokenizer, text_encoder, device
    )
    validation_samples, _ = _encode_records(
        validation_records, (False,), vae, tokenizer, text_encoder, device
    )
    scaling = vae.config.scaling_factor
    del vae, text_encoder
    free_memory()

    scheduler = DDPMScheduler.from_pretrained(config.base_model, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(config.base_model, subfolder="unet")
    unet.requires_grad_(False)
    unet.to(device, dtype)
    controlnet = ControlNetModel.from_pretrained(config.controlnet_model)
    controlnet.to(device, torch.float32).train()
    unet.enable_gradient_checkpointing()
    controlnet.enable_gradient_checkpointing()

    optimizer = torch.optim.AdamW(
        controlnet.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    warmup = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, config.warmup_steps))
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    train_log, validation_log = [], []

    def validate(step):
        losses = _validation_loss(
            controlnet, unet, scheduler, validation_samples, config, scaling, device, dtype
        )
        validation_log.extend(
            {"step": step, "timestep": timestep, "loss": loss}
            for timestep, loss in losses.items()
        )
        print(f"step {step}: validation loss {np.mean(list(losses.values())):.4f}")

    def sample_batches():
        while True:
            order = random.sample(range(len(train_samples)), len(train_samples))
            for start in range(0, len(order), config.batch_size):
                yield [train_samples[i] for i in order[start:start + config.batch_size]]

    validate(0)
    batches = sample_batches()
    progress = tqdm(range(1, config.max_steps + 1), desc="Training")
    for step in progress:
        step_loss = 0.0
        for _ in range(config.gradient_accumulation):
            batch = next(batches)
            mean = torch.stack([sample["mean"] for sample in batch])
            std = torch.stack([sample["std"] for sample in batch])
            latents = ((mean + std * torch.randn_like(std)) * scaling).to(device)
            condition = torch.stack([sample["condition"] for sample in batch])
            condition = condition.to(device).float() / 255
            text = torch.stack(
                [
                    empty_text
                    if random.random() < config.empty_prompt_rate
                    else sample["text"]
                    for sample in batch
                ]
            ).to(device)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps, (len(batch),), device=device
            )
            loss = _denoising_loss(
                controlnet, unet, scheduler, latents, condition, text,
                torch.randn_like(latents), timesteps, dtype,
            ).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"The training loss is not finite at step {step}.")
            scaler.scale(loss / config.gradient_accumulation).backward()
            step_loss += loss.item() / config.gradient_accumulation

        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            controlnet.parameters(), config.max_grad_norm
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        warmup.step()
        optimizer.zero_grad(set_to_none=True)
        train_log.append(
            {
                "step": step,
                "loss": step_loss,
                "gradient_norm": float(gradient_norm),
                "learning_rate": learning_rate,
            }
        )
        progress.set_postfix(loss=f"{step_loss:.4f}")

        if step % config.checkpoint_every == 0 or step == config.max_steps:
            controlnet.save_pretrained(output_dir / f"checkpoint-{step}" / "controlnet")
            validate(step)

    pd.DataFrame(train_log).to_csv(output_dir / "train_log.csv", index=False)
    pd.DataFrame(validation_log).to_csv(output_dir / "validation_log.csv", index=False)
    # Written last: its presence marks the run as complete.
    description_path.write_text(json.dumps(run_description, indent=2), encoding="utf-8")

    del controlnet, unet, optimizer
    free_memory()
    return load_history(output_dir)
