"""Audit the DetecDiv forecasts against annotations and measure subgroup errors."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import laplace
from sklearn.metrics import average_precision_score

from detecdiv import DETECDIV_MD5, FRAME_MINUTES, load_track, observed_lifespan, recording_split
from forecast import FRAMES, SEED, resize_frames, verify_archive

RESULTS = Path("yeast_video/results/detecdiv")
SCORES = ("shuffled", "ordered", "last_frame_score")
FALSE_ALARM_TARGET = 0.10


def cutoff(labels, scores):
    """Select the lowest cutoff meeting the validation false-positive budget."""
    negatives = np.sort(scores[~labels])[::-1]
    return float(np.nextafter(negatives[int(FALSE_ALARM_TARGET * len(negatives))], np.inf))


def event_frames(states, start, stop):
    return np.array(
        [frame for frame in range(start + 1, stop)
         if states[frame - 1] == 3 and states[frame] in (1, 2)],
        dtype=int,
    )


def next_event(events, decision, horizon):
    following = events[np.searchsorted(events, decision, side="right"):]
    return int(following[0]) if following.size and following[0] <= decision + horizon else -1


def enrich_predictions(archive_path, predictions_path):
    rows_by_cell = defaultdict(list)
    with predictions_path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        rows_by_cell[row["movie"], int(row["mother"])].append(row)

    checked = set()
    with ZipFile(archive_path) as archive:
        tracks, partitions = recording_split(archive)
        for track in tracks:
            group = (track.position, track.cell)
            if group not in rows_by_cell:
                continue
            video, states = load_track(archive, track)
            start, stop = observed_lifespan(states)
            events = event_frames(states, start, stop)
            for row in rows_by_cell.pop(group):
                decision = int(row["last_frame"])
                event = next_event(events, decision, horizon=3)
                key = (*group, decision)
                if (key in checked or partitions[track.position] != row["split"]
                        or not (start + FRAMES - 1 <= decision < stop - 3)
                        or int(event >= 0) != int(row["label"])):
                    raise ValueError(f"Invalid or duplicate prediction at {key}.")
                checked.add(key)
                image = resize_frames(video[decision:decision + 1])[0]
                row.update(
                    event=event,
                    prior_boundaries=int(np.searchsorted(events, decision, side="right")),
                    sharpness=float(np.var(laplace(image.astype(np.float32)))),
                )
    if rows_by_cell:
        raise ValueError("Some predicted cells were absent from the source archive.")
    return rows


def columns(rows, model):
    return (
        np.array([bool(int(row["label"])) for row in rows], dtype=bool),
        np.array([float(row[model]) for row in rows], dtype=float),
    )


def measure(rows, model, threshold, frame_minutes):
    label, score = columns(rows, model)
    alert = score >= threshold
    tp = int(np.count_nonzero(alert & label))
    fp = int(np.count_nonzero(alert & ~label))
    fn = int(np.count_nonzero(~alert & label))
    tn = int(np.count_nonzero(~alert & ~label))
    events = set()
    warning = {}
    for row, sent in zip(rows, alert):
        if row["event"] >= 0:
            key = (row["movie"], row["mother"], row["event"])
            events.add(key)
            if sent:
                lead = (row["event"] - int(row["last_frame"])) * frame_minutes
                warning[key] = max(lead, warning.get(key, 0))
    return {
        "windows": len(rows), "cell_tracks": len({(row["movie"], row["mother"]) for row in rows}),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(rows) if rows else None,
        "never_alert_accuracy": float((~label).mean()) if rows else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "average_precision": float(average_precision_score(label, score)) if label.any() else None,
        "prevalence": float(label.mean()) if rows else None,
        "sampled_events": len(events), "sampled_events_caught": len(warning),
        "median_warning_minutes": float(np.median(list(warning.values()))) if warning else None,
    }


def cell_bootstrap(rows):
    _, cell_indices = np.unique([f'{row["movie"]}/{row["mother"]}' for row in rows], return_inverse=True)
    cells = np.unique(cell_indices).size
    draws = np.random.default_rng(SEED).multinomial(cells, np.full(cells, 1 / cells), size=2000)
    return draws[:, cell_indices]


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, (0.025, 0.975)).tolist() if finite.size else None


def subgroup(rows, model, threshold, field, boundary, weights):
    labels, scores = columns(rows, model)
    high = np.array([row[field] >= boundary for row in rows], dtype=bool)
    alerts = scores >= threshold
    groups = {name: measure([row for row, pick in zip(rows, mask) if pick], model, threshold, FRAME_MINUTES)
              for name, mask in (("lower", ~high), ("higher", high))}
    deltas = {}
    for metric, target in (("recall", labels), ("false_positive_rate", ~labels)):
        rates = []
        for mask in (~high, high):
            eligible = target & mask
            denominator = weights @ eligible
            rates.append(np.divide(weights @ (eligible & alerts), denominator,
                                   out=np.full(len(weights), np.nan), where=denominator > 0))
        lower, higher = groups["lower"][metric], groups["higher"][metric]
        deltas[metric] = {
            "higher_minus_lower": higher - lower if lower is not None and higher is not None else None,
            "cell_bootstrap_95_interval": interval(rates[1] - rates[0]),
        }
    return {"boundary": boundary, **groups, "gaps": deltas}


def paired_ap(rows, comparison, weights):
    labels, scores = columns(rows, "shuffled")
    _, baseline = columns(rows, comparison)
    difference = average_precision_score(labels, scores) - average_precision_score(labels, baseline)
    deltas = [average_precision_score(labels, scores, sample_weight=w)
              - average_precision_score(labels, baseline, sample_weight=w) for w in weights if w @ labels]
    return {"ap_difference": float(difference), "cell_bootstrap_95_interval": interval(np.array(deltas))}


def ranking_lift(rows, model, weights):
    labels, scores = columns(rows, model)
    if not labels.any():
        return None
    replicates = [average_precision_score(labels, scores, sample_weight=w) - np.average(labels, weights=w)
                  for w in weights if w @ labels]
    return {
        "ap_above_prevalence": float(average_precision_score(labels, scores) - labels.mean()),
        "cell_bootstrap_95_interval": interval(np.array(replicates)),
    }


def local_audit(archive, output):
    verify_archive(archive, DETECDIV_MD5)
    rows = enrich_predictions(archive, RESULTS / "predictions.csv")
    validation = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    weights = cell_bootstrap(test)
    validation_weights = cell_bootstrap(validation)
    # Partition by the recording's unlabeled covariates. Absolute edge strength
    # can differ across views, so use the test recording's own sharpness median.
    boundaries = {field: float(np.median([row[field] for row in test]))
                  for field in ("prior_boundaries", "sharpness")}
    results = {}
    for model in SCORES:
        threshold = cutoff(*columns(validation, model))
        results[model] = {
            "cutoff": threshold,
            "validation": measure(validation, model, threshold, FRAME_MINUTES),
            "test": measure(test, model, threshold, FRAME_MINUTES),
            "test_ranking_lift": ranking_lift(test, model, weights),
            "validation_age_check": subgroup(validation, model, threshold, "prior_boundaries",
                                             boundaries["prior_boundaries"], validation_weights),
            "subgroups": {field: subgroup(test, model, threshold, field, boundary, weights)
                          for field, boundary in boundaries.items()},
        }
    report = {
        "labels_reconstructed": len(rows),
        "false_positive_rate_limit_on_validation": FALSE_ALARM_TARGET,
        "window_sampling": "Up to 12 windows sampled uniformly per track",
        "models": results,
        "shuffled_versus_last_frame": paired_ap(test, "last_frame_score", weights),
        "shuffled_versus_ordered": paired_ap(test, "ordered", weights),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "local.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "local_windows.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} validation and test windows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/forecast-audit"))
    args = parser.parse_args()
    local_audit(args.archive, args.output)


if __name__ == "__main__":
    main()
