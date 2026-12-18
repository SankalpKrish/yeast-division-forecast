"""Test local Swain adaptation while holding out entire microscope views."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch.nn import functional as F

from audit import cutoff, event_frames, measure, next_event
from audit_transfer import (
    SWAIN_FRAME_MINUTES, SWAIN_HORIZON, SWAIN_INPUT_STEP, swain_tracks, verify_swain_archive,
)
from detecdiv import load_track, observed_lifespan
from forecast import FRAMES, SEED, resize_frames
from phase_data import SIZE
from phase_forecast import PhaseForecast, alert_budget_cutoff, pixels
from refine import write_windows

HISTORY = SWAIN_INPUT_STEP * (FRAMES - 1)
OFFSETS = {
    "frozen": np.arange(-HISTORY, 1, SWAIN_INPUT_STEP),
    "adapted_5min": np.arange(-HISTORY, 1, SWAIN_INPUT_STEP),
    "adapted_native": np.arange(-HISTORY, 1),
    "adapted_event": np.arange(-HISTORY, 1, SWAIN_INPUT_STEP),
}
EPOCHS = 5
WINDOWS_PER_CELL = 48


def stage(archive_path):
    verify_swain_archive(archive_path)
    rows, videos, states, decisions = [], [], [], []
    cursor = 0
    with ZipFile(archive_path) as archive:
        for track in swain_tracks(archive):
            video, labels = load_track(archive, track)
            start, stop = observed_lifespan(labels)
            events = event_frames(labels, start, stop)
            videos.append(resize_frames(video[start:stop], SIZE))
            states.append(labels[start:stop] - 1)
            for frame in range(start + HISTORY, stop - SWAIN_HORIZON):
                event = next_event(events, frame, SWAIN_HORIZON)
                rows.append(dict(movie=track.position, mother=track.cell,
                                 last_frame=frame, event=event, label=int(event >= 0)))
                decisions.append(cursor + frame - start)
            cursor += stop - start
    return rows, np.concatenate(videos), np.concatenate(states), np.array(decisions)


def sample_by_cell(rows, indices, rng):
    cells = defaultdict(list)
    for index in indices:
        row = rows[index]
        cells[row["movie"], row["mother"]].append(index)
    selected = [rng.choice(indices, min(WINDOWS_PER_CELL, len(indices)), replace=False)
                for indices in cells.values()]
    return rng.permutation(np.concatenate(selected))


def trainable_model(weights):
    torch.manual_seed(SEED)
    model = PhaseForecast()
    model.load_state_dict(weights)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 0.0005},
        {"params": model.phase.parameters(), "lr": 0.0015},
        {"params": model.forecast.parameters(), "lr": 0.0015},
    ], weight_decay=0.01)
    return model, optimizer


def fit(weights, rows, frames, states, decisions, training, offsets):
    rng = np.random.default_rng(SEED)
    model, optimizer = trainable_model(weights)
    label = np.array([row["label"] for row in rows], dtype=np.float32)
    positive = float(label[training].sum())
    weight = torch.tensor((len(training) - positive) / positive, dtype=torch.float32)
    for _ in range(EPOCHS):
        model.train()
        order = sample_by_cell(rows, training, rng)
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            inputs = decisions[batch, None] + offsets
            score, phase = model(pixels(frames[inputs], augment=True))
            forecast_loss = F.binary_cross_entropy_with_logits(score, torch.from_numpy(label[batch]),
                                                               pos_weight=weight)
            phase_loss = F.cross_entropy(phase.flatten(0, 1), torch.from_numpy(states[inputs].ravel()).long())
            optimizer.zero_grad(set_to_none=True)
            (forecast_loss + 0.6 * phase_loss).backward()
            optimizer.step()
    return model


def fit_events(weights, rows, frames, states, decisions, training, offsets):
    rng = np.random.default_rng(SEED)
    model, optimizer = trainable_model(weights)
    events, negatives = defaultdict(list), defaultdict(list)
    for index in training:
        row = rows[index]
        cell = row["movie"], row["mother"]
        if row["event"] >= 0:
            events[(*cell, row["event"])].append(index)
        else:
            negatives[cell].append(index)
    groups = [(windows, negatives[position, mother]) for (position, mother, _), windows in events.items()
              if negatives[position, mother]]
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 16):
            batches = [groups[index] for index in order[start:start + 16]]
            positive, control = zip(*batches)
            paired = np.stack([rng.choice(indices, 4, replace=len(indices) < 4) for indices in control])
            leads = np.concatenate(positive)
            inputs = decisions[np.r_[leads, paired.ravel()], None] + offsets
            score, phase = model(pixels(frames[inputs], augment=True))
            positive_scores, negative_scores = score[:len(leads)], score[len(leads):].reshape(-1, 4)
            # A smooth maximum gives each real event one contribution to the loss.
            event_scores = torch.stack([0.5 * (torch.logsumexp(window / 0.5, dim=0) - np.log(window.numel()))
                                        for window in positive_scores.split([len(group) for group in positive])])
            forecast_loss = F.softplus(-event_scores).mean() + F.softplus(negative_scores).mean()
            ranking_loss = F.softplus(negative_scores - event_scores[:, None]).mean()
            phase_loss = F.cross_entropy(phase.flatten(0, 1), torch.from_numpy(states[inputs].ravel()).long())
            optimizer.zero_grad(set_to_none=True)
            (forecast_loss + 0.4 * ranking_loss + 0.6 * phase_loss).backward()
            optimizer.step()
    return model


@torch.inference_mode()
def score_windows(model, frames, decisions, offsets):
    # Encode each frame once, then reuse it in overlapping causal windows.
    model.eval()
    latent = torch.cat([model.encoder(pixels(frames[start:start + 256])[:, None])
                        for start in range(0, len(frames), 256)])
    scores = []
    for start in range(0, len(decisions), 256):
        inputs = decisions[start:start + 256, None] + offsets
        forecast, _ = model.forecast_history(latent[inputs])
        scores.append(forecast.sigmoid().numpy())
    return np.concatenate(scores)


def split_rows(rows):
    views, cells = (np.array([row[field] for row in rows]) for field in ("movie", "mother"))
    reserved = np.zeros(len(rows), dtype=bool)
    rng = np.random.default_rng(SEED)
    for view in np.unique(views):
        in_view = views == view
        track_ids = np.unique(cells[in_view])
        reference = rng.choice(track_ids, max(1, len(track_ids) // 4), replace=False)
        reserved |= in_view & np.isin(cells, reference)
    for view in np.unique(views):
        held_out = views == view
        yield str(view), np.flatnonzero(~held_out & ~reserved), np.flatnonzero(~held_out & reserved), np.flatnonzero(held_out)


def summarize(rows, variants, mode):
    report = {}
    for variant in variants:
        result = measure(rows, f"{variant}_{mode}", 0, SWAIN_FRAME_MINUTES)
        del result["average_precision"]
        report[variant] = result
    return report


def paired_event_intervals(rows, candidates):
    events = defaultdict(set)
    warned = defaultdict(set)
    for row in rows:
        if row["event"] < 0:
            continue
        cell = (row["movie"], row["mother"])
        events[cell].add(row["event"])
        for model in ("frozen", *candidates):
            if row[f"{model}_matched"] >= 0:
                warned[cell, model].add(row["event"])

    # Preserve the number of cells drawn per imaging view in each replicate.
    cells = sorted(events)
    rng = np.random.default_rng(SEED)
    draws = np.zeros((2000, len(cells)), dtype=int)
    for view in sorted({cell[0] for cell in cells}):
        indices = [i for i, cell in enumerate(cells) if cell[0] == view]
        draws[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=len(draws))
    exposure = draws @ np.array([len(events[cell]) for cell in cells])
    original = np.array([len(warned[cell, "frozen"]) for cell in cells])
    return {
        model: np.quantile((draws @ (np.array([len(warned[cell, model]) for cell in cells]) - original))
                           / exposure, [0.025, 0.975]).tolist()
        for model in candidates
    }


def run(archive, checkpoint, output):
    rows, frames, states, decisions = stage(archive)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
    frozen = PhaseForecast()
    frozen.load_state_dict(weights)
    original = score_windows(frozen, frames, decisions, OFFSETS["frozen"])
    folds = {}
    for view, training, reference, test in split_rows(rows):
        test_labels = np.array([bool(rows[index]["label"]) for index in test])
        inference = np.r_[reference, test]
        fold = {
            "training_windows_available": len(training), "reference_windows": len(reference), "test_windows": len(test),
            "training_cells": len({(rows[i]["movie"], rows[i]["mother"]) for i in training}),
            "reference_cells": len({(rows[i]["movie"], rows[i]["mother"]) for i in reference}),
            "test_cells": len({rows[i]["mother"] for i in test}), "models": {},
        }
        for name, offsets in OFFSETS.items():
            scores = original[inference]
            if name != "frozen":
                train = fit_events if name == "adapted_event" else fit
                model = train(weights, rows, frames, states, decisions, training, offsets)
                scores = score_windows(model, frames, decisions[inference], offsets)
            reference_scores, test_scores = np.split(scores, [len(reference)])
            thresholds = {
                "matched": cutoff(test_labels, test_scores),
                "reference": alert_budget_cutoff(reference_scores),
            }
            for index, score in zip(test, test_scores, strict=True):
                rows[index][name] = float(score)
                for mode, threshold in thresholds.items():
                    rows[index][f"{name}_{mode}"] = float(score) - threshold
            fold["models"][name] = {
                "average_precision": float(average_precision_score(test_labels, test_scores)),
                "cutoffs": thresholds,
            }
            print(f"{view} {name}: ranking {fold['models'][name]['average_precision']:.3f}", flush=True)
        view_rows = [rows[index] for index in test]
        fold["matched_10_percent_false_alarm"] = summarize(view_rows, OFFSETS, "matched")
        folds[view] = fold

    report = {
        "frame_minutes": SWAIN_FRAME_MINUTES, "history_minutes": HISTORY * SWAIN_FRAME_MINUTES,
        "horizon_minutes": SWAIN_HORIZON * SWAIN_FRAME_MINUTES,
        "epochs_per_fold": EPOCHS, "window_training_max_windows_per_cell_per_epoch": WINDOWS_PER_CELL,
        "event_training": "Each event contributes one loss from its preceding windows, paired with four "
                          "no-event windows from the same cell.",
        "folds": folds,
        "mean_view_average_precision": {
            name: float(np.mean([fold["models"][name]["average_precision"] for fold in folds.values()]))
            for name in OFFSETS
        },
        "matched_10_percent_false_alarm": summarize(rows, OFFSETS, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, OFFSETS, "reference"),
        "paired_event_recall_change_95_interval": paired_event_intervals(rows, tuple(OFFSETS)[1:]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoint", type=Path, default=Path("yeast_video/results/refinement/phase_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-transfer"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
