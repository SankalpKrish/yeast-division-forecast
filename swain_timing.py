"""Forecast Swain events using image-inferred stage and its causal duration."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score
import torch
from torch.nn import functional as F

from audit import cutoff
from audit_transfer import SWAIN_HORIZON
from forecast import SEED
from phase_forecast import PhaseForecast, alert_budget_cutoff, pixels
from refine import write_windows
from swain_transfer import HISTORY, split_rows, stage, summarize

DURATION_BINS = 64
INNER_FOLDS = 3
STAGE_EPOCHS = 12


@dataclass(frozen=True)
class Track:
    view: str
    start: int
    stop: int
    rows: np.ndarray


def get_tracks(rows, decisions):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["movie"], row["mother"]].append(index)
    return [Track(view, int(decisions[indices[0]] - HISTORY), int(decisions[indices[-1]] + SWAIN_HORIZON + 1),
                  np.array(indices)) for (view, _), indices in groups.items()]


def train_stages(weights, frames, states, tracks, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PhaseForecast()
    model.load_state_dict(weights)
    indices = np.concatenate([np.arange(track.start, track.stop) for track in tracks])
    counts = np.bincount(states[indices], minlength=3)
    class_weight = torch.tensor(np.sqrt(counts.mean() / np.maximum(counts, 1)), dtype=torch.float32)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 0.0012},
        {"params": model.phase.parameters(), "lr": 0.002},
    ], weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STAGE_EPOCHS, eta_min=0.0001)
    for _ in range(STAGE_EPOCHS):
        model.train()
        order = rng.permutation(indices)
        for batch in np.array_split(order, int(np.ceil(len(order) / 128))):
            x = pixels(frames[batch, None], augment=True)
            latent = model.encoder(x)
            logits = model.phase(F.dropout(latent, p=0.12, training=True))
            losses = F.cross_entropy(logits, torch.from_numpy(states[batch]).long(), weight=class_weight,
                                     label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            optimizer.step()
        scheduler.step()
    return model, class_weight


@torch.inference_mode()
def classify_stages(model, class_weight, frames):
    model.eval()
    predictions = []
    for offset in range(0, len(frames), 256):
        x = pixels(frames[offset:offset + 256])[:, None]
        logits = model.phase(model.encoder(torch.cat((x, x.flip(-1)))))
        probabilities = (logits - class_weight.log()).softmax(dim=-1)
        normal, flipped = probabilities.chunk(2)
        predictions.append(((normal + flipped) / 2).numpy())
    return np.concatenate(predictions)


def learn_durations(states, tracks):
    """Estimate observed phase dwell times using only training-cell annotations."""
    at_risk = np.zeros((3, DURATION_BINS))
    ended = np.zeros_like(at_risk)
    transitions = np.ones((3, 3)) - np.eye(3)
    for track in tracks:
        labels = states[track.start:track.stop]
        ages = np.arange(len(labels)) - np.maximum.accumulate(
            np.where(np.r_[True, labels[1:] != labels[:-1]], np.arange(len(labels)), 0)
        )
        ages = np.minimum(ages, DURATION_BINS - 1)
        np.add.at(at_risk, (labels, ages), 1)
        change = np.flatnonzero(labels[1:] != labels[:-1])
        np.add.at(ended, (labels[change], ages[change]), 1)
        np.add.at(transitions, (labels[change], labels[change + 1]), 1)
    hazard = (gaussian_filter1d(ended, 1.5) + 0.25) / (gaussian_filter1d(at_risk, 1.5) + 5)
    transitions /= transitions.sum(axis=1, keepdims=True)
    initial = at_risk / at_risk.sum()
    return hazard, transitions, initial


def filter_phases(probabilities, durations):
    """Track phase and time in phase using each frame and its past only."""
    hazard, transitions, initial = durations
    probabilities = np.asarray(probabilities)
    belief = initial.copy()
    prior = initial.sum(axis=1)
    next_age = np.minimum(np.arange(DURATION_BINS) + 1, DURATION_BINS - 1)
    no_event = np.ones_like(initial)
    for _ in range(SWAIN_HORIZON):
        continued = transitions @ no_event[:, 0]
        continued[2] = 0
        no_event = (1 - hazard) * no_event[:, next_age] + hazard * continued[:, None]

    result = []
    for current in probabilities:
        evidence = np.maximum(current / prior, 0.01)
        belief *= evidence[:, None]
        belief /= belief.sum()
        phases = belief.sum(axis=1)
        large_age = belief[2] @ np.arange(DURATION_BINS) / max(phases[2], 1e-8)
        result.append(np.r_[phases, large_age, 1 - np.sum(belief * no_event)])
        exit_mass = (belief * hazard).sum(axis=1)
        stay = belief * (1 - hazard)
        belief[:, 1:] = stay[:, :-1]
        belief[:, -1] += stay[:, -1]
        belief[:, 0] = exit_mass @ transitions
    return np.stack(result)


def trailing_average(features, span):
    total = np.vstack((np.zeros((1, features.shape[1])), features.cumsum(axis=0)))
    end = np.arange(1, len(total))
    start = np.maximum(end - span, 0)
    return (total[end] - total[start]) / (end - start)[:, None]


def forecast_features(probabilities, filtered):
    """Describe recent image-inferred phases and their elapsed time."""
    large = filtered[:, 2]
    confident_large = large >= 0.65
    frames = np.arange(len(large))
    since_other = frames - np.maximum.accumulate(np.where(~confident_large, frames, -1))
    phase_drop = np.r_[0., np.maximum(large[:-1] - large[1:], 0)]
    return np.column_stack((
        filtered, probabilities, since_other,
        *[trailing_average(probabilities, size) for size in (3, 6, 12, 24, 36)],
        *[trailing_average(filtered[:, :3], size) for size in (6, 15, 30)],
        *[trailing_average(phase_drop[:, None], size) for size in (6, 18, 36)],
    ))


def crossfit(weights, frames, states, tracks, fit_rows, evaluation_rows, count):
    seen = set(fit_rows.tolist())
    wanted = set(evaluation_rows.tolist())
    training = [track for track in tracks if int(track.rows[0]) in seen]
    evaluation = [track for track in tracks if int(track.rows[0]) in wanted]
    rng = np.random.default_rng(SEED)
    groups = [[] for _ in range(INNER_FOLDS)]
    for view in sorted({track.view for track in training}):
        indices = rng.permutation([i for i, track in enumerate(training) if track.view == view])
        for group, indices in zip(groups, np.array_split(indices, INNER_FOLDS)):
            group.extend(indices.tolist())
    fitted, evaluated, stage_predictions = {}, defaultdict(list), defaultdict(list)
    for fold, heldout in enumerate(groups):
        fit = [track for index, track in enumerate(training) if index not in heldout]
        hold = [training[index] for index in heldout]
        model, class_weight = train_stages(weights, frames, states, fit, SEED + fold)
        probs = classify_stages(model, class_weight, frames)
        durations = learn_durations(states, fit)
        for track in [*hold, *evaluation]:
            interval = slice(track.start, track.stop)
            local = probs[interval]
            tracked = filter_phases(local, durations)
            features = forecast_features(local, tracked)[HISTORY:-SWAIN_HORIZON]
            group = int(track.rows[0])
            if group in seen:
                fitted[group] = features
            else:
                evaluated[group].append(features)
                stage_predictions[group].append(local[HISTORY:-SWAIN_HORIZON])
        print(f"  Stage model {fold + 1}/{INNER_FOLDS} predicted its withheld cells.", flush=True)
    matrix = np.empty((count, next(iter(fitted.values())).shape[1]))
    stages = np.full((count, 3), np.nan)
    for track in training:
        matrix[track.rows] = fitted[int(track.rows[0])]
    for track in evaluation:
        first = int(track.rows[0])
        matrix[track.rows] = np.mean(evaluated[first], axis=0)
        stages[track.rows] = np.mean(stage_predictions[first], axis=0)
    return matrix, stages


def run(archive, checkpoint, baseline, output):
    rows, frames, states, decisions = stage(archive)
    tracks = get_tracks(rows, decisions)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
    reports = {}
    for view, train, reference, test in split_rows(rows):
        print(f"Holding out {view}.", flush=True)
        prediction_rows = np.r_[reference, test]
        features, phase = crossfit(weights, frames, states, tracks, train, prediction_rows, len(rows))
        risk = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=7, min_samples_leaf=100,
                                              l2_regularization=12, learning_rate=0.07,
                                              early_stopping=False, random_state=SEED)
        risk.fit(features[train], labels[train])
        scores = {
            "duration_filter": features[prediction_rows, 4],
            "causal_timing": risk.predict_proba(features[prediction_rows])[:, 1],
        }
        reports[view] = {"phase_balanced_accuracy": float(balanced_accuracy_score(
            states[decisions[test]], phase[test].argmax(axis=1))), "models": {}}
        for name, values in scores.items():
            reference_scores, test_scores = np.split(values, [len(reference)])
            thresholds = {"matched": cutoff(labels[test], test_scores), "reference": alert_budget_cutoff(reference_scores)}
            for index, value in zip(test, test_scores, strict=True):
                rows[index][name] = float(value)
                for mode, threshold in thresholds.items():
                    rows[index][f"{name}_{mode}"] = float(value) - threshold
            reports[view]["models"][name] = {"ap": float(average_precision_score(labels[test], test_scores)),
                                             "cutoffs": thresholds}
        print(f"{view}: phase accuracy {reports[view]['phase_balanced_accuracy']:.3f}; "
              f"timing AP {reports[view]['models']['causal_timing']['ap']:.3f}.", flush=True)

    variants = ("duration_filter", "causal_timing")
    report = {
        "folds": reports,
        "mean_view_average_precision": {name: float(np.mean([fold["models"][name]["ap"] for fold in reports.values()]))
                                        for name in variants},
        "matched_10_percent_false_alarm": summarize(rows, variants, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, variants, "reference"),
        "comparison_source": str(baseline),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoint", type=Path, default=Path("yeast_video/results/refinement/phase_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-timing"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.checkpoint, Path("yeast_video/results/swain-transfer/metrics.json"), args.output)


if __name__ == "__main__":
    main()
