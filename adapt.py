"""Continue masked VideoMAE training on DetecDiv and compare the frozen probes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score
from transformers import VideoMAEForPreTraining, VideoMAEModel

from detecdiv import DETECDIV_MD5, prepare
from forecast import FRAMES, IMAGE_SIZE, MODEL_ID, SEED, embed, evaluate, verify_archive, video_pixels

CHECKPOINT = "encoder_last_block.safetensors"
MASK_RATIO = 0.90


def tube_masks(config, count: int, generator: torch.Generator, device: str) -> torch.Tensor:
    spatial_patches = (IMAGE_SIZE // config.patch_size) ** 2
    masked_patches = round(spatial_patches * MASK_RATIO)
    order = torch.rand(count, spatial_patches, generator=generator).argsort(dim=1)
    mask = torch.zeros(count, spatial_patches, dtype=torch.bool).scatter_(1, order[:, :masked_patches], True)
    return mask.repeat(1, FRAMES // config.tubelet_size).to(device)


def validation_loss(model, videos, indices, batch_size: int, device: str) -> float:
    generator = torch.Generator().manual_seed(SEED + 1)
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            pixels = video_pixels(videos[selected], device)
            mask = tube_masks(model.config, len(selected), generator, device)
            total += model(pixel_values=pixels, bool_masked_pos=mask).loss.item() * len(selected)
    return total / len(indices)


def train(videos, training, validation, batch_size: int, device: str, output: Path) -> dict:
    torch.manual_seed(SEED)
    model = VideoMAEForPreTraining.from_pretrained(MODEL_ID, num_frames=FRAMES, image_size=IMAGE_SIZE)
    model.eval().requires_grad_(False).to(device)
    block = model.videomae.encoder.layer[-1].requires_grad_(True)
    before = {key: value.detach().cpu().clone() for key, value in block.state_dict().items()}
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-5)
    generator = torch.Generator().manual_seed(SEED)
    initial = validation_loss(model, videos, validation, batch_size, device)
    started = time.monotonic()
    losses = []
    for start in range(0, len(training), batch_size):
        selected = training[start:start + batch_size]
        pixels = video_pixels(videos[selected], device)
        mask = tube_masks(model.config, len(selected), generator, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(pixel_values=pixels, bool_masked_pos=mask).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite reconstruction loss after {len(losses)} steps.")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if len(losses) % 16 == 0:
            print(f"Masked training step {len(losses)}. Reconstruction loss {np.mean(losses[-16:]):.4f}", flush=True)
    elapsed = time.monotonic() - started
    final = validation_loss(model, videos, validation, batch_size, device)
    weights = {key: value.detach().cpu().contiguous() for key, value in block.state_dict().items()}
    if not any(not torch.equal(before[key], value) for key, value in weights.items()):
        raise RuntimeError("Masked training did not update the encoder block.")
    save_file(weights, output / CHECKPOINT)
    return {
        "checkpoint": MODEL_ID, "device": device, "encoder_layers_updated": 1,
        "trainable_parameters": sum(value.numel() for value in block.parameters()),
        "encoder_parameters": sum(value.numel() for value in model.videomae.parameters()),
        "training_clips": len(training), "validation_clips": len(validation), "batch_size": batch_size,
        "optimizer_steps": len(losses), "learning_rate": 1e-5, "requested_tube_mask_fraction": MASK_RATIO,
        "training_seconds": elapsed, "validation_reconstruction_mse_before": initial,
        "validation_reconstruction_mse_after": final,
    }


def prediction_rows(path: Path) -> dict:
    with path.open(newline="") as stream:
        return {(row["split"], row["movie"], row["mother"], row["last_frame"]): row
                for row in csv.DictReader(stream)}


def paired_comparison(current: Path, baseline: Path) -> dict:
    updated = prediction_rows(current)
    original = prediction_rows(baseline)
    if updated.keys() != original.keys() or any(updated[key]["label"] != original[key]["label"] for key in updated):
        raise ValueError("The previous and updated forecasts must use identical evaluation windows and targets.")
    rng = np.random.default_rng(SEED)
    comparison = {}
    for split in ("validation", "test"):
        keys = [key for key in updated if key[0] == split]
        y = np.array([int(updated[key]["label"]) for key in keys])
        candidate = np.array([float(updated[key]["adapted_ordered"]) for key in keys])
        tracks = sorted({key[1:3] for key in keys})
        group_ids = {track: index for index, track in enumerate(tracks)}
        groups = np.array([group_ids[key[1:3]] for key in keys])
        bootstrap = rng.multinomial(len(tracks), np.full(len(tracks), 1 / len(tracks)), size=1000)
        comparison[split] = {}
        for name in ("ordered", "shuffled"):
            old = np.array([float(original[key][name]) for key in keys])
            delta = average_precision_score(y, candidate) - average_precision_score(y, old)
            replicates = []
            for counts in bootstrap:
                weights = counts[groups]
                if y @ weights:
                    a = average_precision_score(y, candidate, sample_weight=weights)
                    b = average_precision_score(y, old, sample_weight=weights)
                    replicates.append(a - b)
            comparison[split][name] = {"delta_ap": delta,
                                       "track_bootstrap_95_percent_interval": np.quantile(replicates, [0.025, 0.975]).tolist()}
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("yeast_video/results/detecdiv/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/detecdiv-adapted"))
    parser.add_argument("--training-clips", type=int, default=768)
    parser.add_argument("--training-batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.training_clips, args.training_batch_size, args.cpu_threads) < 1:
        parser.error("Clip count, batch size, and CPU threads must be positive.")

    verify_archive(args.archive, DETECDIV_MD5)
    args.output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    clips, videos = prepare(args.archive, horizon=3, clips_per_track=12, output=args.output)
    split = np.array([clip.split for clip in clips])
    rng = np.random.default_rng(SEED)
    training = rng.permutation(np.flatnonzero(split == "train"))[:args.training_clips]
    validation = rng.permutation(np.flatnonzero(split == "validation"))[:64]
    print(f"Masked reconstruction on {len(training)} training clips using {device.upper()}.", flush=True)
    stats = train(videos, training, validation, args.training_batch_size, device, args.output)
    (args.output / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)

    model = VideoMAEModel.from_pretrained(MODEL_ID, num_frames=FRAMES, image_size=IMAGE_SIZE)
    model.encoder.layer[-1].load_state_dict(load_file(args.output / CHECKPOINT))
    started = time.monotonic()
    features = embed(videos, 16, device, model=model, variants=("ordered",))["ordered"]
    report = evaluate(clips, {"adapted_ordered": features}, args.output)
    report["embedding_seconds"] = time.monotonic() - started
    report["versus_frozen"] = paired_comparison(args.output / "predictions.csv", args.baseline)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
