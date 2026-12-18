"""Test a causal cell-cycle clock driven by the existing recent-event head."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import torch

from audit import cutoff
from audit_transfer import SWAIN_HORIZON
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_sequence import CausalForecast, normalized, packed, stage_tracks
from swain_transfer import split_rows, summarize

MAX_AGE = 96
EVIDENCE_WEIGHT = 0.45


def renewal_hazard(tracks):
    """Estimate the cycle-length distribution with right-censored last cycles."""
    exposure = np.zeros(MAX_AGE)
    division = np.zeros(MAX_AGE)
    for track in tracks:
        target = track["target"].numpy()
        eligible = np.flatnonzero(target >= 0)
        ids = track["events"].numpy()
        events = ids[ids >= 0]
        if not len(events):
            continue
        # Absolute event IDs differ by a constant from track-local positions.
        last_observed = eligible[-1] + SWAIN_HORIZON
        recent = track["recent"].numpy()
        onsets = np.flatnonzero((recent == 1) & np.r_[True, recent[:-1] == 0])
        if not len(onsets):
            continue
        intervals = np.diff(onsets)
        for length in intervals:
            exposure[:min(MAX_AGE, length)] += 1
            division[min(MAX_AGE - 1, length - 1)] += 1
        exposure[:min(MAX_AGE, max(0, last_observed - onsets[-1]))] += 1
    mass = gaussian_filter1d(exposure, 1.4) + 1
    hazard = (gaussian_filter1d(division, 1.4) + 0.04) / (mass + 3)
    return hazard, mass / mass.sum()


def renewal_scores(recent, hazard, initial, recent_prevalence):
    """Update the distribution over the time since last division causally."""
    stay = 1 - hazard
    end_age = np.minimum(np.arange(len(hazard)) + 1, len(hazard) - 1)
    no_division = np.ones_like(initial)
    for _ in range(SWAIN_HORIZON):
        no_division = stay * no_division[end_age]

    state = initial.copy()
    result = np.empty(len(recent))
    ratios = ((logit(np.clip(recent, 1e-5, 1 - 1e-5)) - logit(recent_prevalence))
              * EVIDENCE_WEIGHT)
    for index, ratio in enumerate(ratios):
        state[:3] *= np.exp(ratio)
        state /= state.sum()
        result[index] = state @ (1 - no_division)
        reset = state @ hazard
        continuing = state * stay
        state[1:] = continuing[:-1]
        state[-1] += continuing[-1]
        state[0] = reset
    return result


@torch.inference_mode()
def image_signals(model, tracks):
    signals = {}
    for start in range(0, len(tracks), 8):
        cells = tracks[start:start + 8]
        video = normalized(packed(cells, "frames"))
        forecast, phase, recent = model(video)
        flip_forecast, flip_phase, flip_recent = model(video.flip(-1))
        logits = (0.5 * (forecast + flip_forecast)).numpy()
        phase_probability = (0.5 * (phase + flip_phase)).softmax(-1).numpy()
        recent_probability = (0.5 * (recent + flip_recent)).sigmoid().numpy()
        for index, track in enumerate(cells):
            length = len(track["frames"])
            signals[track["start"]] = (logits[index, :length], phase_probability[index, :length],
                                       recent_probability[index, :length])
    return signals


def build_features(cells, signals, calibration, hazard, initial, prevalence, num_rows):
    features = np.full((num_rows, 3), np.nan)
    for track in cells:
        begin, end = track["start"], track["end"]
        forecast, phase, recent = signals[begin]
        observed = calibration.predict_proba(logit(np.clip(recent, 1e-5, 1 - 1e-5)).reshape(-1, 1))[:, 1]
        clock = renewal_scores(observed, hazard, initial, prevalence)
        visible = track["target"] >= 0
        features[begin:end] = np.column_stack((forecast, logit(np.clip(clock, 1e-5, 1 - 1e-5)),
                                              logit(np.clip(phase[:, 2], 1e-5, 1 - 1e-5))))[visible]
    return features


def run(archive, checkpoints, output):
    tracks, rows = stage_tracks(archive)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    folds = {}
    for view, train, reference, test in split_rows(rows):
        model = CausalForecast()
        model.load_state_dict(torch.load(checkpoints / f"{view}.pt", map_location="cpu", weights_only=True)["weights"])
        model.eval()
        fit_starts, ref_starts, test_starts = (set(indices.tolist()) for indices in (train, reference, test))
        training = [track for track in tracks if track["start"] in fit_starts]
        calibration = [track for track in tracks if track["start"] in ref_starts]
        evaluation = [track for track in tracks if track["start"] in test_starts]
        signals = image_signals(model, calibration + evaluation)
        recent_scores = np.concatenate([signals[track["start"]][2] for track in calibration])
        recent_labels = np.concatenate([track["recent"].numpy() for track in calibration])
        recent_calibrator = LogisticRegression(C=0.2).fit(logit(np.clip(recent_scores, 1e-5, 1 - 1e-5)).reshape(-1, 1),
                                                         recent_labels)
        hazard, initial = renewal_hazard(training)
        features = build_features(calibration + evaluation, signals, recent_calibrator, hazard, initial,
                                  float(recent_labels.mean()), len(rows))
        fusion = LogisticRegression(C=0.05).fit(features[reference], labels[reference])
        result = {
            "sequence": expit(features[np.r_[reference, test], 0]),
            "renewal": expit(features[np.r_[reference, test], 1]),
            "fused": fusion.predict_proba(features[np.r_[reference, test]])[:, 1],
        }
        folds[view] = {}
        for name, scores in result.items():
            ref_scores, heldout = np.split(scores, [len(reference)])
            thresholds = {"matched": cutoff(labels[test], heldout),
                          "reference": alert_budget_cutoff(ref_scores),
                          "labeled_reference": cutoff(labels[reference], ref_scores)}
            for i, score in zip(test, heldout, strict=True):
                rows[i][name] = float(score)
                for mode, threshold in thresholds.items():
                    rows[i][f"{name}_{mode}"] = float(score) - threshold
            folds[view][name] = {
                "heldout_ap": float(average_precision_score(labels[test], heldout)), "cutoffs": thresholds,
            }
        print(view, {name: round(r["heldout_ap"], 3) for name, r in folds[view].items()}, flush=True)
    names = ("sequence", "renewal", "fused")
    report = {
        "folds": folds,
        "mean_heldout_ap": {name: float(np.mean([r[name]["heldout_ap"] for r in folds.values()])) for name in names},
        "matched_10_percent_false_alarm": summarize(rows, names, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, names, "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, names, "labeled_reference"),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoints", type=Path, default=Path("yeast_video/results/swain-sequence-early"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-renewal"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.archive, args.checkpoints, args.output)


if __name__ == "__main__":
    main()
