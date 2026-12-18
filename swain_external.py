"""Audit Swain forecasts on the annotated 60× views reserved from training."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score
import torch

from audit import cutoff, event_frames, measure, next_event
from detecdiv import observed_lifespan
from phase_data import tracks_60x, verify_60x_archive
from refine import write_windows
from swain_hazard import HorizonForecast, predict as predict_hazard
from swain_pretrain import FORECAST_5MIN, REPEAT_5MIN_TO_2_5MIN, pack_pretraining_clip
from swain_sequence import CausalForecast, predict
from swain_transfer import HISTORY

NAMES = ("microscope_pretraining", "swain_release", "swain_hazard", "microscope_transfer")


def stage_external(path):
    verify_60x_archive(path)
    cells, rows = [], []
    with ZipFile(path) as archive:
        tracks, partition = tracks_60x(archive)
        for track in tracks:
            if partition[track.position] != "test":
                continue
            raw = loadmat(io.BytesIO(archive.read(track.member)), variable_names=["deep", "vid"])
            phases = raw["deep"].ravel()
            first, stop = observed_lifespan(phases)
            events = event_frames(phases, first, stop)
            rgb = raw["vid"][..., first:stop].transpose(3, 2, 0, 1)
            bundle = pack_pretraining_clip(rgb, phases[first:stop], events, first)
            bundle["start"] = len(rows)
            for frame in range(first + HISTORY // REPEAT_5MIN_TO_2_5MIN, stop - FORECAST_5MIN):
                event = next_event(events, frame, FORECAST_5MIN)
                rows.append(dict(movie=track.position, mother=track.cell, last_frame=frame,
                                 event=event, label=int(event >= 0)))
            bundle["end"] = len(rows)
            if bundle["end"] - bundle["start"] != int((bundle["target"] >= 0).sum()):
                raise ValueError("The 60× forecast window is misaligned to its source annotations.")
            if bundle["end"] > bundle["start"]:
                cells.append(bundle)
    return cells, rows


def sequence_model(weights, stronger=False):
    model = CausalForecast(stronger)
    model.load_state_dict(weights)
    return model.eval()


def stream_scores(model, scorer, cells, length):
    # Full 60× tracks have longer runs than Swain. Score without padding other cells.
    scores = np.empty(length)
    for cell in cells:
        start, end = cell["start"], cell["end"]
        local = cell | {"start": 0, "end": end - start}
        result = scorer(model, [local], end - start)
        scores[start:end] = result[0] if isinstance(result, tuple) else result
    return scores


def run(archive, root, output):
    cells, rows = stage_external(archive)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    pretrained = torch.load(root / "swain-cross-microscope/pretraining.pt", map_location="cpu", weights_only=True)
    release = torch.load(root / "swain-release/swain_model.pt", map_location="cpu", weights_only=True)
    predictions = {
        "microscope_pretraining": stream_scores(sequence_model(pretrained["weights"], True), predict, cells, len(rows)),
        "swain_release": np.mean([stream_scores(sequence_model(weights, regularized), predict, cells, len(rows))
                                  for weights, regularized in zip(release["weights"], release["regularized"], strict=True)],
                                 axis=0),
    }
    for name, directory in (("swain_hazard", "swain-hazard"), ("microscope_transfer", "swain-cross-microscope")):
        forecasts = []
        for checkpoint in sorted((root / directory).glob("raw_pos*.pt")):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if name == "swain_hazard":
                model = HorizonForecast()
                model.load_state_dict(saved["weights"])
                scorer = predict_hazard
            else:
                model, scorer = sequence_model(saved["weights"], True), predict
            forecasts.append(stream_scores(model.eval(), scorer, cells, len(rows)))
        if len(forecasts) != 3:
            raise ValueError(f"Expected three Swain view checkpoints in {directory}.")
        predictions[name] = np.mean(forecasts, axis=0)
    with (root / "refinement/phase_60x_test.csv").open(newline="") as source:
        sampled = {(r["movie"], int(r["mother"]), int(r["last_frame"])): r for r in csv.DictReader(source)}
    subset = []
    for index, row in enumerate(rows):
        key = row["movie"], row["mother"], row["last_frame"]
        if key in sampled:
            if row["label"] != int(sampled[key]["label"]) or row["event"] != int(sampled[key]["event"]):
                raise ValueError("A shared 60× window has different outcomes.")
            row["phase_model"] = float(sampled[key]["refined"])
            subset.append(index)
    if len(subset) != len(sampled):
        raise ValueError("The earlier 60× benchmark contains unseen windows.")

    all_results, shared_results = {}, {}
    shared_labels = labels[subset]
    for model, scores in predictions.items():
        threshold = cutoff(labels, scores)
        for row, score in zip(rows, scores, strict=True):
            row[model] = float(score)
        all_results[model] = measure(rows, model, threshold, 5)
        shared_results[model] = measure([rows[i] for i in subset], model, cutoff(shared_labels, scores[subset]), 5)
    shared_scores = np.array([rows[i]["phase_model"] for i in subset])
    shared_results["phase_model"] = measure([rows[i] for i in subset], "phase_model",
                                            cutoff(shared_labels, shared_scores), 5)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps({
        "all_eligible_60x_windows": all_results,
        "same_windows_as_original_60x_audit": shared_results,
        "cadence_minutes": 5,
        "cutoffs": "Retrospective 10% false-alarm budget on each evaluation set",
        "note": "The model input repeats the latest available 5-minute image on the intermediate 2.5-minute step.",
    }, indent=2, allow_nan=False) + "\n")
    # Make the optional earlier benchmark score a column on every export row.
    for row in rows:
        row.setdefault("phase_model", "")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/detecdiv-60x-timeseries.zip"))
    parser.add_argument("--results", type=Path, default=Path("yeast_video/results"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-external-60x"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.results, args.output)


if __name__ == "__main__":
    main()
