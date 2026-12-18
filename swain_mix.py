"""Compare fixed blends of the causal, pretrained, and timing-aware forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
import torch

from audit import cutoff
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_hazard import HorizonForecast, predict as predict_horizon
from swain_sequence import CausalForecast, predict, stage_tracks
from swain_transfer import paired_event_intervals, split_rows, summarize

BLENDS = {
    "frozen": (1, 0, 0, 0),
    "timing_blend": (0.5, 0, 0.5, 0),
    "scope_blend": (0.5, 0.5, 0, 0),
    "combined": (0.5, 0.25, 0.25, 0),
    "anchored_timing": (0, 0, 0, 1),
}


def anchor_timing(backbone, trained, amount=0.6):
    """Shrink the adapted image and temporal weights toward the original model."""
    return {layer: torch.lerp(backbone[layer], value, amount) if layer in backbone else value
            for layer, value in trained.items()}


def probabilities(tracks, rows, root, view):
    components = (
        ("swain-sequence-early", CausalForecast(), predict),
        ("swain-cross-microscope", CausalForecast(True), predict),
        ("swain-hazard", HorizonForecast(), predict_horizon),
    )
    values = []
    base, timing = None, None
    for directory, model, score in components:
        checkpoint = torch.load(root / directory / f"{view}.pt", map_location="cpu", weights_only=True)
        if checkpoint["view"] != view:
            raise ValueError("A component checkpoint was fitted for another held-out view.")
        if directory == "swain-sequence-early":
            base = checkpoint["weights"]
        if directory == "swain-hazard":
            timing = checkpoint["weights"]
        model.load_state_dict(checkpoint["weights"])
        model.eval()
        prediction = score(model, tracks, len(rows))
        values.append(prediction[0] if isinstance(prediction, tuple) else prediction)
    anchored = HorizonForecast()
    anchored.load_state_dict(anchor_timing(base, timing))
    values.append(predict_horizon(anchored.eval(), tracks, len(rows)))
    return np.stack(values)


def run(archive, root, output):
    tracks, rows = stage_tracks(archive)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    folds = {}
    for view, train, reference, test in split_rows(rows):
        components = probabilities(tracks, rows, root, view)
        folds[view] = {}
        for name, weights in BLENDS.items():
            scores = np.array(weights) @ components
            limits = {"matched": cutoff(labels[test], scores[test]),
                      "reference": alert_budget_cutoff(scores[reference]),
                      "labeled_reference": cutoff(labels[reference], scores[reference])}
            for index in test:
                rows[index][name] = float(scores[index])
                for mode, threshold in limits.items():
                    rows[index][f"{name}_{mode}"] = float(scores[index]) - threshold
            folds[view][name] = {
                "train_ap": float(average_precision_score(labels[train], scores[train])),
                "heldout_ap": float(average_precision_score(labels[test], scores[test])),
                "cutoffs": limits,
            }
        print(view, {name: round(values["heldout_ap"], 3) for name, values in folds[view].items()}, flush=True)
    report = {
        "folds": folds, "weights": BLENDS,
        "generalization": {model: {field: float(np.mean([fold[model][field] for fold in folds.values()]))
                                    for field in ("train_ap", "heldout_ap")} for model in BLENDS},
        "matched_10_percent_false_alarm": summarize(rows, BLENDS, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, BLENDS, "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, BLENDS, "labeled_reference"),
        "event_recall_change_95_interval": paired_event_intervals(rows, tuple(BLENDS)[1:]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--results", type=Path, default=Path("yeast_video/results"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-mix"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.results, args.output)


if __name__ == "__main__":
    main()
