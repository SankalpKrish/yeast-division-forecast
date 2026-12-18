"""Pretrain causal forecasts on separate DetecDiv microscope recordings."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score
import torch

from audit import cutoff, event_frames, next_event
from detecdiv import DETECDIV_MD5, observed_lifespan, recording_split
from forecast import SEED, verify_archive
from phase_data import tracks_60x, verify_60x_archive
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_sequence import fit, predict, prepare_rgb, stage_tracks
from swain_transfer import HISTORY, split_rows, summarize

PRETRAIN_EPOCHS = 9
FINETUNE_EPOCHS = 16
FRAMES_5MIN = 96
REPEAT_5MIN_TO_2_5MIN = 2
FORECAST_5MIN = 3
METHOD = "cross_microscope"


def clip_starts(start, stop, crops, rng):
    """Draw a clip from each portion of a track, when multiple are requested."""
    last_start = stop - FRAMES_5MIN
    if last_start <= start:
        return [start]
    portions = np.array_split(np.arange(start, last_start + 1), crops)
    return [int(rng.choice(portion)) for portion in portions if len(portion)]


def pack_pretraining_clip(frames, phases, events, origin):
    effective_length = REPEAT_5MIN_TO_2_5MIN * len(phases)
    target = np.full(effective_length, -1, dtype=np.int64)
    identity = np.full_like(target, -1)
    recent = np.zeros_like(target)
    for event in events:
        onset = (event - origin) * REPEAT_5MIN_TO_2_5MIN
        if onset >= 0:
            recent[onset:onset + 3] = 1
    # A held frame meets the input cadence but has no new observed outcome.
    for step in range(HISTORY // REPEAT_5MIN_TO_2_5MIN, len(phases) - FORECAST_5MIN):
        event = next_event(events, origin + step, FORECAST_5MIN)
        decision = step * REPEAT_5MIN_TO_2_5MIN
        target[decision], identity[decision] = int(event >= 0), event
    return {
        "frames": torch.from_numpy(np.repeat(prepare_rgb(frames), REPEAT_5MIN_TO_2_5MIN, axis=0)),
        "states": torch.from_numpy(np.repeat(phases.astype(np.int64) - 1, REPEAT_5MIN_TO_2_5MIN)),
        "target": torch.from_numpy(target), "events": torch.from_numpy(identity), "recent": torch.from_numpy(recent),
    }


def training_clips(path, split_loader, crops, rng):
    clips, cells = [], []
    with ZipFile(path) as archive:
        tracks, split = split_loader(archive)
        for track in tracks:
            if split[track.position] != "train":
                continue
            raw = loadmat(io.BytesIO(archive.read(track.member)), variable_names=["deep", "vid"])
            phases = raw["deep"].ravel()
            onset, end = observed_lifespan(phases)
            if end - onset <= HISTORY // REPEAT_5MIN_TO_2_5MIN + FORECAST_5MIN:
                continue
            events = event_frames(phases, onset, end)
            cells.append((track.position, track.cell))
            for begin in clip_starts(onset, end, crops, rng):
                stop = min(begin + FRAMES_5MIN, end)
                frames = raw["vid"][..., begin:stop].transpose(3, 2, 0, 1)
                clips.append(pack_pretraining_clip(frames, phases[begin:stop], events[events < stop], begin))
    print(f"Staged {len(clips)} clips from {len(cells)} training cells in {path.name}.", flush=True)
    return clips, cells


def pretrain(original, extra, destination):
    verify_archive(original, DETECDIV_MD5)
    verify_60x_archive(extra)
    rng = np.random.default_rng(SEED)
    original_rows, original_cells = training_clips(original, recording_split, 1, rng)
    extra_rows, extra_cells = training_clips(extra, tracks_60x, 2, rng)
    model = fit(original_rows + extra_rows, SEED, stronger_regularization=True, epochs=PRETRAIN_EPOCHS)
    torch.save({
        "weights": model.state_dict(), "original_training_cells": original_cells, "extra_training_cells": extra_cells,
        "clips": len(original_rows) + len(extra_rows), "epochs": PRETRAIN_EPOCHS,
    }, destination)
    print(f"Saved weights pretrained on {len(original_cells) + len(extra_cells)} non-Swain cells.", flush=True)


def run(archive, pretraining, output):
    tracks, rows = stage_tracks(archive)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    init = torch.load(pretraining, map_location="cpu", weights_only=True)["weights"]
    folds = {}
    output.mkdir(parents=True, exist_ok=True)
    for fold, (view, train, reference, test) in enumerate(split_rows(rows)):
        print(f"Fine-tuning with {view} held out.", flush=True)
        training_indices, reference_indices = set(train.tolist()), set(reference.tolist())
        training = [track for track in tracks if track["start"] in training_indices]
        validation = [track for track in tracks if track["start"] in reference_indices]
        model = fit(training, SEED + fold, stronger_regularization=True, validation=validation,
                    initial_weights=init, epochs=FINETUNE_EPOCHS, learning_rate=0.001)
        scores, _ = predict(model, tracks, len(rows))
        thresholds = {"matched": cutoff(labels[test], scores[test]),
                      "reference": alert_budget_cutoff(scores[reference]),
                      "labeled_reference": cutoff(labels[reference], scores[reference])}
        for index in test:
            rows[index][METHOD] = float(scores[index])
            for mode, threshold in thresholds.items():
                rows[index][f"{METHOD}_{mode}"] = float(scores[index]) - threshold
        folds[view] = {
            "training_ap": float(average_precision_score(labels[train], scores[train])),
            "heldout_ap": float(average_precision_score(labels[test], scores[test])),
            "selected_epoch": model.selected_epoch, "cutoffs": thresholds,
        }
        torch.save({"weights": model.state_dict(), "view": view, "cutoff": thresholds["reference"],
                    "labeled_cutoff": thresholds["labeled_reference"], "selected_epoch": model.selected_epoch},
                   output / f"{view}.pt")
        print(f"{view}: held-out AP {folds[view]['heldout_ap']:.3f}.", flush=True)
    report = {
        "folds": folds,
        "mean_training_ap": float(np.mean([fold["training_ap"] for fold in folds.values()])),
        "mean_heldout_ap": float(np.mean([fold["heldout_ap"] for fold in folds.values()])),
        "matched_10_percent_false_alarm": summarize(rows, (METHOD,), "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, (METHOD,), "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, (METHOD,), "labeled_reference"),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("pretrain", "evaluate", "both"))
    parser.add_argument("--original", type=Path, default=Path("tmp/detecdiv/lifespanAnnotation.zip"))
    parser.add_argument("--extra", type=Path, default=Path("tmp/detecdiv/detecdiv-60x-timeseries.zip"))
    parser.add_argument("--swain", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-cross-microscope"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    pretraining = args.output / "pretraining.pt"
    if args.step in ("pretrain", "both"):
        pretrain(args.original, args.extra, pretraining)
    if args.step in ("evaluate", "both"):
        run(args.swain, pretraining, args.output)


if __name__ == "__main__":
    main()
