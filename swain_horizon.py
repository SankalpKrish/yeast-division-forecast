"""Calibrate causal forecasts against several horizons using separate cells."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from audit import cutoff, event_frames
from audit_transfer import swain_tracks
from detecdiv import observed_lifespan
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_renewal import image_signals, renewal_hazard, renewal_scores
from swain_sequence import CausalForecast, stage_tracks
from swain_transfer import paired_event_intervals, split_rows, summarize

LEAD_EDGES = np.array([2, 4, 6, 9, 12])
VARIANTS = ("frozen", "recalibrated", "multi_horizon")


def observed_leads(path, rows):
    events = {}
    with ZipFile(path) as archive:
        for track in swain_tracks(archive):
            raw = loadmat(io.BytesIO(archive.read(track.member)), variable_names=["deep"])
            labels = raw["deep"].ravel()
            start, stop = observed_lifespan(labels)
            events[track.position, track.cell] = event_frames(labels, start, stop), stop
    leads, complete = [], []
    for row in rows:
        event_times, stop = events[row["movie"], row["mother"]]
        frame = row["last_frame"]
        i = np.searchsorted(event_times, frame, side="right")
        lead = event_times[i] - frame if i < len(event_times) else np.inf
        leads.append(lead)
        complete.append(stop > frame + LEAD_EDGES[-1])
    return np.array(leads), np.array(complete)


def causal_features(cells, signals, clock, calibrator, prevalence, count):
    features = np.full((count, 11), np.nan)
    hazard, initial = clock
    for cell in cells:
        start, end = cell["start"], cell["end"]
        forecast, phase, recent = signals[start]
        recent_logits = logit(np.clip(recent, 1e-5, 1 - 1e-5))
        event_probability = calibrator.predict_proba(recent_logits.reshape(-1, 1))[:, 1]
        cycle = renewal_scores(event_probability, hazard, initial, prevalence)
        time = np.arange(len(recent))
        lag2, lag6 = np.maximum(0, time - 2), np.maximum(0, time - 6)
        recent_nearby = np.maximum.reduce([recent[np.maximum(0, time - step)] for step in range(5)])
        active = cell["target"] >= 0
        batch = np.column_stack((
            forecast, forecast[lag2], forecast - forecast[lag6],
            phase[:, 2], phase[lag2, 2], phase[:, 2] - phase[lag6, 2],
            recent_logits, recent_logits[lag2], recent_nearby,
            logit(np.clip(cycle, 1e-5, 1 - 1e-5)), phase[:, 0],
        ))
        features[start:end] = batch[active]
    return features


def run(archive, checkpoints, output, stronger_regularization=False):
    tracks, rows = stage_tracks(archive)
    observed, complete = observed_leads(archive, rows)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    if not np.array_equal(observed <= 6, labels):
        raise ValueError("The recorded event labels disagree with the 15-minute lead bins.")
    category = np.searchsorted(LEAD_EDGES, observed, side="left")
    folds = {}
    for view, train, reference, test in split_rows(rows):
        model = CausalForecast(stronger_regularization)
        model.load_state_dict(torch.load(checkpoints / f"{view}.pt", map_location="cpu", weights_only=True)["weights"])
        model.eval()
        groups = (set(indices.tolist()) for indices in (train, reference, test))
        training, calibration, evaluation = ([cell for cell in tracks if cell["start"] in indices] for indices in groups)
        signals = image_signals(model, calibration + evaluation)
        recent_scores = np.concatenate([signals[cell["start"]][2] for cell in calibration])
        recent_labels = np.concatenate([cell["recent"].numpy() for cell in calibration])
        calibrator = LogisticRegression(C=0.2).fit(logit(np.clip(recent_scores, 1e-5, 1 - 1e-5)).reshape(-1, 1),
                                                   recent_labels)
        features = causal_features(calibration + evaluation, signals, renewal_hazard(training), calibrator,
                                   float(recent_labels.mean()), len(rows))
        # The release's label calibration cells stay outside image-model training.
        binary = make_pipeline(StandardScaler(), LogisticRegression(C=0.04))
        binary.fit(features[reference], labels[reference])
        multi = make_pipeline(StandardScaler(), LogisticRegression(C=0.08, max_iter=300))
        complete_ref = reference[complete[reference]]
        multi.fit(features[complete_ref], category[complete_ref])

        indices = np.r_[reference, test]
        scores = {
            "frozen": expit(features[indices, 0]),
            "recalibrated": binary.predict_proba(features[indices])[:, 1],
            "multi_horizon": multi.predict_proba(features[indices])[:, multi.classes_ <= 2].sum(axis=1),
        }
        folds[view] = {}
        for name, combined in scores.items():
            reference_scores, test_scores = np.split(combined, [len(reference)])
            limits = {"matched": cutoff(labels[test], test_scores),
                      "reference": alert_budget_cutoff(reference_scores),
                      "labeled_reference": cutoff(labels[reference], reference_scores)}
            for i, score in zip(test, test_scores, strict=True):
                rows[i][name] = float(score)
                for mode, threshold in limits.items():
                    rows[i][f"{name}_{mode}"] = float(score) - threshold
            folds[view][name] = {"ap": float(average_precision_score(labels[test], test_scores)), "cutoffs": limits}
        print(view, {name: round(fold["ap"], 3) for name, fold in folds[view].items()}, flush=True)
    report = {
        "folds": folds,
        "mean_heldout_ap": {name: float(np.mean([fold[name]["ap"] for fold in folds.values()])) for name in VARIANTS},
        "matched_10_percent_false_alarm": summarize(rows, VARIANTS, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, VARIANTS, "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, VARIANTS, "labeled_reference"),
        "event_recall_change_95_interval": paired_event_intervals(rows, VARIANTS[1:]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoints", type=Path, default=Path("yeast_video/results/swain-sequence-early"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-horizon"))
    parser.add_argument("--stronger-regularization", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.archive, args.checkpoints, args.output, args.stronger_regularization)


if __name__ == "__main__":
    main()
