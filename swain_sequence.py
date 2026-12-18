"""Learn causal Swain forecasts and stage changes from complete cell tracks."""

from __future__ import annotations

import argparse
from copy import deepcopy
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from audit import cutoff, event_frames, next_event
from audit_transfer import SWAIN_HORIZON, swain_tracks, verify_swain_archive
from detecdiv import observed_lifespan
from forecast import SEED, resize_frames
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_transfer import HISTORY, paired_event_intervals, split_rows, summarize

IMAGE_SIDE = 40
EPOCHS = 20
VARIANT = "causal_sequence"


def prepare_rgb(rgb):
    margin = rgb.shape[-2] // 10
    stop = rgb.shape[-2] - margin
    return np.stack([resize_frames(rgb[:, channel, margin:stop], IMAGE_SIDE)
                     for channel in range(3)], axis=1)


def stage_tracks(path):
    verify_swain_archive(path)
    tracks, rows = [], []
    with ZipFile(path) as archive:
        for track in swain_tracks(archive):
            # Keep the full recorded focal stack; normalize each channel independently.
            with io.BytesIO(archive.read(track.member)) as source:
                raw = loadmat(source, variable_names=["deep", "vid"])
            labels = raw["deep"].ravel()
            start, stop = observed_lifespan(labels)
            rgb = raw["vid"][..., start:stop].transpose(3, 2, 0, 1)
            frames = prepare_rgb(rgb)
            event_times = event_frames(labels, start, stop)
            target = np.full(stop - start, -1, dtype=int)
            event_ids = np.full_like(target, -1)
            event_recent = np.zeros_like(target)
            local_events = event_times - start
            for phase_change in local_events:
                event_recent[phase_change:phase_change + 3] = 1
            start_row = len(rows)
            for frame in range(start + HISTORY, stop - SWAIN_HORIZON):
                event = next_event(event_times, frame, SWAIN_HORIZON)
                target[frame - start] = int(event >= 0)
                event_ids[frame - start] = event
                rows.append(dict(movie=track.position, mother=track.cell, last_frame=frame,
                                 event=event, label=int(event >= 0)))
            tracks.append(dict(start=start_row, end=len(rows), frames=torch.from_numpy(frames),
                               states=torch.from_numpy((labels[start:stop] - 1).astype(np.int64)),
                               target=torch.from_numpy(target), events=torch.from_numpy(event_ids),
                               recent=torch.from_numpy(event_recent)))
    return tracks, rows


class CausalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.temporal = nn.Conv1d(width, width, 3, dilation=dilation)
        self.readout = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Conv1d(width, width, 1))
        self.norm = nn.LayerNorm(width)

    def forward(self, sequence):
        normalized = self.norm(sequence.transpose(1, 2)).transpose(1, 2)
        return sequence + self.readout(self.temporal(F.pad(normalized, (self.pad, 0))))


class CausalForecast(nn.Module):
    def __init__(self, stronger_regularization=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 12, 5, stride=2, padding=2), nn.GroupNorm(3, 12), nn.SiLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.GroupNorm(4, 20), nn.SiLU(),
            nn.Conv2d(20, 28, 3, stride=2, padding=1), nn.GroupNorm(4, 28), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(112, 36), nn.LayerNorm(36), nn.SiLU(),
        )
        dropout = 0.3 if stronger_regularization else 0.2
        self.temporal = nn.Sequential(*(CausalBlock(36, rate, dropout) for rate in (1, 2, 4, 8, 16)))
        self.phase = nn.Linear(36, 3)
        self.recent = nn.Linear(36, 1)
        self.forecast = nn.Sequential(nn.Dropout(dropout + 0.05), nn.Linear(39, 16), nn.SiLU(), nn.Linear(16, 1))

    def encode(self, video):
        batch, frames = video.shape[:2]
        shape = video.shape[-2:]
        gray = video.mean(dim=2)
        t = torch.arange(frames, device=video.device)
        motion = gray - gray[:, (t - 2).clamp(min=0)]
        accumulated = F.pad(gray.cumsum(dim=1), (0, 0, 0, 0, 1, 0))
        end, begin = (t - 5).clamp(min=1), (t - 27).clamp(min=0)
        older = (accumulated[:, end] - accumulated[:, begin]) / (end - begin)[None, :, None, None]
        inputs = torch.cat((video, motion[:, :, None], (gray - older)[:, :, None]), dim=2)
        latent = self.encoder(inputs.reshape(batch * frames, 5, *shape)).reshape(batch, frames, 36)
        return self.temporal(latent.transpose(1, 2)).transpose(1, 2)

    def forward(self, video):
        context = self.encode(video)
        phase = self.phase(context)
        score = self.forecast(torch.cat((context, phase.softmax(dim=-1)), dim=-1)).squeeze(-1)
        return score, phase, self.recent(context).squeeze(-1)


def warp_tracks(frames):
    """Change camera geometry and focal contrast consistently across a track."""
    batch, time = frames.shape[:2]
    rotation = 0.32 * (torch.rand(batch) - 0.5)
    zoom = 0.85 + 0.35 * torch.rand(batch)
    shift = 0.14 * (torch.rand(batch, 2) - 0.5)
    x, y = (rotation.cos() * zoom), (rotation.sin() * zoom)
    matrix = torch.stack((x, -y, shift[:, 0], y, x, shift[:, 1]), dim=1).reshape(batch, 2, 3)
    grid = F.affine_grid(matrix, (batch, 3, IMAGE_SIDE, IMAGE_SIDE), align_corners=False)
    grid = grid[:, None].expand(-1, time, -1, -1, -1).reshape(-1, IMAGE_SIDE, IMAGE_SIDE, 2)
    warped = F.grid_sample(frames.flatten(0, 1), grid, padding_mode="reflection", align_corners=False)
    warped = warped.reshape(frames.shape)
    substitute = warped.mean(dim=2, keepdim=True)
    replace = torch.rand((batch, 1, 3, 1, 1)) < 0.12
    return torch.where(replace, substitute, warped)


def normalized(video, augment=False, stronger_regularization=False):
    frames = video.float().div(127.5).sub_(1)
    if augment:
        shape = (len(video), 1, 1, 1, 1)
        frames = torch.where(torch.rand(shape) < 0.5, frames.flip(-1), frames)
        frames = torch.where(torch.rand(shape) < 0.35, frames.flip(-2), frames)
        gain = 0.8 + 0.4 * torch.rand((len(video), 1, 3, 1, 1))
        frames = frames * gain + (torch.rand(shape) - 0.5) * 0.3
        if stronger_regularization:
            frames = warp_tracks(frames)
        else:
            dy, dx = torch.randint(-2, 3, (2,)).tolist()
            padded = F.pad(frames.flatten(0, 1), (2, 2, 2, 2), mode="reflect")
            frames = padded[..., 2 + dy:2 + dy + IMAGE_SIDE, 2 + dx:2 + dx + IMAGE_SIDE].reshape(frames.shape)
    return frames


def packed(tracks, key, value=0):
    return pad_sequence([track[key] for track in tracks], batch_first=True, padding_value=value)


def event_peaks(score, events):
    peaks = []
    for scores, labels in zip(score, events, strict=True):
        positive = labels >= 0
        for event in labels[positive].unique():
            group = scores[labels == event]
            peaks.append(0.5 * (torch.logsumexp(group / 0.5, dim=0) - np.log(group.numel())))
    return torch.stack(peaks) if peaks else score.new_empty(0)


def fit(tracks, seed, stronger_regularization=False, validation=(), *,
        initial_weights=None, epochs=EPOCHS, learning_rate=0.0016):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalForecast(stronger_regularization)
    if initial_weights is not None:
        model.load_state_dict(initial_weights)
    averaged = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.08 if stronger_regularization else 0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    best, best_score, best_epoch = None, -np.inf, epochs
    if validation:
        valid_indices = np.concatenate([np.arange(track["start"], track["end"]) for track in validation])
        valid_outcomes = np.concatenate([track["target"][track["target"] >= 0].numpy() for track in validation])
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(tracks))
        for group in np.array_split(order, int(np.ceil(len(order) / 4))):
            cells = [tracks[index] for index in group]
            score, phase, recent = model(normalized(packed(cells, "frames"), augment=True,
                                                    stronger_regularization=stronger_regularization))
            targets = packed(cells, "target", -1)
            events = packed(cells, "events", -1)
            states = packed(cells, "states", -1)
            ended = packed(cells, "recent")
            valid = targets >= 0
            window_loss = F.binary_cross_entropy_with_logits(score[valid], targets[valid].float(),
                                                            pos_weight=score.new_tensor(4.0))
            peaks = event_peaks(score, events)
            event_loss = F.softplus(-peaks).sum() / max(len(peaks), 1) + F.softplus(score[targets == 0]).mean()
            phase_loss = F.cross_entropy(phase.flatten(0, 1), states.flatten(), ignore_index=-1,
                                         weight=score.new_tensor([1.4, 1, 1]), label_smoothing=0.02)
            recent_loss = F.binary_cross_entropy_with_logits(recent[states >= 0], ended[states >= 0].float(),
                                                            pos_weight=score.new_tensor(4.0))
            loss = 0.65 * window_loss + 0.7 * event_loss + 0.75 * phase_loss + 0.4 * recent_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4)
            optimizer.step()
            with torch.no_grad():
                for shadow, trained in zip(averaged.parameters(), model.parameters(), strict=True):
                    shadow.lerp_(trained, 0.1 if epoch else 0.25)
        schedule.step()
        if (epoch + 1) % 5 == 0:
            print(f"  Completed epoch {epoch + 1}/{epochs}.", flush=True)
        if validation and epoch + 1 in (6, 9, 12, 15, 18, epochs):
            ranking, _ = predict(averaged, validation, int(valid_indices.max()) + 1)
            validation_ap = average_precision_score(valid_outcomes, ranking[valid_indices])
            if validation_ap >= best_score + 0.006:
                best, best_score, best_epoch = deepcopy(averaged.state_dict()), validation_ap, epoch + 1
    if best is not None:
        averaged.load_state_dict(best)
    averaged.selected_epoch = best_epoch
    return averaged.eval()


@torch.inference_mode()
def predict(model, tracks, count):
    scores = np.full(count, np.nan)
    phases = np.full((count, 3), np.nan)
    for start in range(0, len(tracks), 8):
        cells = tracks[start:start + 8]
        video = normalized(packed(cells, "frames"))
        logits, phase, _ = model(video)
        flip_logits, flip_phase, _ = model(video.flip(-1))
        for index, track in enumerate(cells):
            use = track["target"] >= 0
            interval = slice(track["start"], track["end"])
            scores[interval] = (0.5 * (logits[index, :len(use)][use] + flip_logits[index, :len(use)][use])).sigmoid().numpy()
            phases[interval] = (0.5 * (phase[index, :len(use)][use] + flip_phase[index, :len(use)][use])).softmax(-1).numpy()
    return scores, phases


def run(archive, output, stronger_regularization=False, reuse_checkpoints=False, early_stop=False):
    tracks, rows = stage_tracks(archive)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    folds = {}
    output.mkdir(parents=True, exist_ok=True)
    for fold, (view, train, reference, test) in enumerate(split_rows(rows)):
        print(f"Holding out {view}.", flush=True)
        training = set(train.tolist())
        fit_tracks = [track for track in tracks if track["start"] in training]
        reference_starts = set(reference.tolist())
        validation = [track for track in tracks if track["start"] in reference_starts] if early_stop else []
        checkpoint = output / f"{view}.pt"
        if reuse_checkpoints:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["view"] != view:
                raise ValueError(f"Checkpoint {checkpoint} belongs to a different holdout.")
            model = CausalForecast(stronger_regularization)
            model.load_state_dict(saved["weights"])
            model.selected_epoch = saved.get("selected_epoch", EPOCHS)
            model.eval()
        else:
            model = fit(fit_tracks, SEED + fold, stronger_regularization, validation)
        scores, _ = predict(model, tracks, len(rows))
        thresholds = {"matched": cutoff(labels[test], scores[test]),
                      "reference": alert_budget_cutoff(scores[reference]),
                      "labeled_reference": cutoff(labels[reference], scores[reference])}
        for index in test:
            rows[index][VARIANT] = float(scores[index])
            for mode, threshold in thresholds.items():
                rows[index][f"{VARIANT}_{mode}"] = float(scores[index]) - threshold
        folds[view] = {
            "training_ap": float(average_precision_score(labels[train], scores[train])),
            "heldout_ap": float(average_precision_score(labels[test], scores[test])),
            "selected_epoch": model.selected_epoch,
            "cutoffs": thresholds,
        }
        if not reuse_checkpoints:
            torch.save({"weights": model.state_dict(), "view": view, "cutoff": thresholds["reference"],
                        "labeled_cutoff": thresholds["labeled_reference"], "selected_epoch": model.selected_epoch},
                       checkpoint)
        print(f"{view}: train AP {folds[view]['training_ap']:.3f}; held-out AP {folds[view]['heldout_ap']:.3f}.", flush=True)
    report = {
        "folds": folds, "epochs": EPOCHS, "stronger_regularization": stronger_regularization,
        "early_stop_using_reference_cells": early_stop,
        "mean_training_ap": float(np.mean([result["training_ap"] for result in folds.values()])),
        "mean_heldout_ap": float(np.mean([result["heldout_ap"] for result in folds.values()])),
        "matched_10_percent_false_alarm": summarize(rows, (VARIANT,), "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, (VARIANT,), "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, (VARIANT,), "labeled_reference"),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-sequence"))
    parser.add_argument("--stronger-regularization", action="store_true")
    parser.add_argument("--reuse-checkpoints", action="store_true")
    parser.add_argument("--early-stop", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.output, args.stronger_regularization, args.reuse_checkpoints, args.early_stop)


if __name__ == "__main__":
    main()
