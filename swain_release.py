"""Compare and freeze the Swain sequence forecast at reference-set cutoffs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch

from audit import cutoff
from forecast import SEED
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_sequence import CausalForecast, fit, predict, prepare_rgb, stage_tracks
from swain_transfer import HISTORY, paired_event_intervals, split_rows, summarize

MODELS = ("sequence", "regularized", "early_stop", "ensemble")
PRECISION_TARGET = 0.60
MIN_REFERENCE_ALERTS = 30


def choose_cutoffs(labels, scores):
    precision, _, thresholds = precision_recall_curve(labels, scores)
    alert_counts = len(scores) - np.searchsorted(np.sort(scores), thresholds, side="left")
    eligible = thresholds[(precision[:-1] >= PRECISION_TARGET) & (alert_counts >= MIN_REFERENCE_ALERTS)]
    strict = float(eligible[0]) if len(eligible) else float(np.nextafter(1.0, np.inf))
    return {
        "reference": alert_budget_cutoff(scores),
        "labeled_reference": cutoff(labels, scores),
        "precision_reference": strict,
    }


def load_sequence(path, regularized):
    model = CausalForecast(regularized)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
    return model.eval()


def metrics(rows, archived, checkpoint_dirs):
    labels = np.array([row["label"] for row in rows], dtype=bool)
    folds = {}
    for view, train, reference, test in split_rows(rows):
        predictions = {}
        for name, directory in checkpoint_dirs.items():
            model = load_sequence(directory / f"{view}.pt", name == "regularized")
            scores, _ = predict(model, archived, len(rows))
            predictions[name] = scores
        predictions["ensemble"] = (predictions["sequence"] + predictions["regularized"]) / 2
        folds[view] = {}
        for name, scores in predictions.items():
            thresholds = choose_cutoffs(labels[reference], scores[reference])
            thresholds["matched"] = cutoff(labels[test], scores[test])
            folds[view][name] = {
                "training_ap": float(average_precision_score(labels[train], scores[train])),
                "heldout_ap": float(average_precision_score(labels[test], scores[test])),
                "cutoffs": thresholds,
                "reference_precision_alerts": int(np.count_nonzero(scores[reference] >= thresholds["precision_reference"])),
            }
            for index in test:
                rows[index][name] = float(scores[index])
                for rule, threshold in thresholds.items():
                    rows[index][f"{name}_{rule}"] = float(scores[index]) - threshold
    return folds


def compare(archive, checkpoints, output):
    tracks, rows = stage_tracks(archive)
    folds = metrics(rows, tracks, checkpoints)
    # Preserve the already-verified event-trained scores and their original cutoffs.
    incumbent = Path("yeast_video/results/swain-transfer/predictions.csv")
    with incumbent.open(newline="") as stream:
        for row, baseline in zip(rows, csv.DictReader(stream), strict=True):
            key = ("movie", "mother", "last_frame", "event", "label")
            if any(str(row[field]) != baseline[field] for field in key):
                raise ValueError("The sequence and incumbent evaluations use different windows.")
            row["frozen_matched"] = float(baseline["adapted_event_matched"])
            row["frozen_reference"] = float(baseline["adapted_event_reference"])
    report = {
        "folds": folds,
        "generalization": {
            name: {field: float(np.mean([result[name][field] for result in folds.values()]))
                   for field in ("training_ap", "heldout_ap")}
            for name in MODELS
        },
        "matched_10_percent_false_alarm": summarize(rows, ("frozen", *MODELS), "matched"),
        "matched_event_recall_gain_95_interval": paired_event_intervals(rows, MODELS),
        "unlabeled_reference_alert_budget": summarize(rows, ("frozen", *MODELS), "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, MODELS, "labeled_reference"),
        "labeled_reference_precision_target": {
            "target": PRECISION_TARGET, "minimum_alerts": MIN_REFERENCE_ALERTS,
            "results": summarize(rows, MODELS, "precision_reference"),
        },
        "baseline": "Previous event-trained Swain model",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def freeze(archive, output, variant):
    tracks, rows = stage_tracks(archive)
    # Reserve each view's designated reference cells and combine the rest for fit.
    train = set()
    reference = set()
    for _, fit_rows, ref_rows, _ in split_rows(rows):
        train.update(fit_rows.tolist())
        reference.update(ref_rows.tolist())
    reference = np.array(sorted(reference))
    train_tracks = [track for track in tracks if track["start"] in train]
    reference_starts = set(reference.tolist())
    models = ([False, True] if variant == "ensemble" else [variant == "regularized"])
    weights, predictions = [], []
    for regularized in models:
        validation = [track for track in tracks if track["start"] in reference_starts] if variant == "early_stop" else []
        model = fit(train_tracks, SEED, regularized, validation)
        score, _ = predict(model, tracks, len(rows))
        weights.append(model.state_dict())
        predictions.append(score)
    scores = np.mean(predictions, axis=0)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    thresholds = choose_cutoffs(labels[reference], scores[reference])
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights, "regularized": models, "cutoffs": thresholds, "variant": variant},
               output / "swain_model.pt")
    print(f"Saved {variant} model from {len(train_tracks)} training cells with separate reference cutoffs.", flush=True)


@torch.inference_mode()
def score_track(checkpoint, input_path, destination, mode):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    video = np.load(input_path, allow_pickle=False)
    if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8 or len(video) <= HISTORY:
        raise ValueError("Use a uint8 NPY array (time, height, width, 3) with at least 15 frames at 2.5-minute intervals.")
    frames = torch.from_numpy(prepare_rgb(video.transpose(0, 3, 1, 2)))
    tracks = [dict(frames=frames, target=torch.zeros(len(frames)), start=0, end=len(frames))]
    predictions = []
    for state, regularized in zip(bundle["weights"], bundle["regularized"], strict=True):
        model = CausalForecast(regularized)
        model.load_state_dict(state)
        model.eval()
        scores, _ = predict(model, tracks, len(frames))
        predictions.append(scores)
    scores = np.mean(predictions, axis=0)
    threshold = bundle["cutoffs"][mode]
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", "score", "alert"))
        for frame, score in enumerate(scores):
            if frame >= HISTORY:
                writer.writerow((frame, float(score), int(score >= threshold)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("compare", "freeze", "predict"))
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-release"))
    parser.add_argument("--variant", choices=MODELS)
    parser.add_argument("--track", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--cutoff", choices=("reference", "labeled_reference", "precision_reference"),
                        default="labeled_reference")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.step == "freeze":
        if args.variant is None:
            parser.error("Freezing requires --variant.")
        freeze(args.archive, args.output, args.variant)
    elif args.step == "predict":
        if args.track is None or args.predictions is None:
            parser.error("Prediction requires --track and --predictions.")
        score_track(args.output / "swain_model.pt", args.track, args.predictions, args.cutoff)
    else:
        checkpoints = {name: Path("yeast_video/results") / directory for name, directory in (
            ("sequence", "swain-sequence"), ("regularized", "swain-sequence-regularized"),
            ("early_stop", "swain-sequence-early"),
        )}
        compare(args.archive, checkpoints, args.output)


if __name__ == "__main__":
    main()
