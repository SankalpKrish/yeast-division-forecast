"""Re-run the frozen Swain early-stop fit and save epoch loss curves."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from forecast import SEED
from swain_sequence import (
    CausalForecast,
    EPOCHS,
    event_peaks,
    normalized,
    packed,
    predict,
    stage_tracks,
)
from swain_transfer import split_rows


def objective_parts(model, cells):
    score, phase, recent = model(normalized(packed(cells, "frames")))
    targets = packed(cells, "target", -1)
    events = packed(cells, "events", -1)
    states = packed(cells, "states", -1)
    ended = packed(cells, "recent")
    valid = targets >= 0

    window = F.binary_cross_entropy_with_logits(
        score[valid], targets[valid].float(), pos_weight=score.new_tensor(4.0)
    )
    peaks = event_peaks(score, events)
    event = F.softplus(-peaks).sum() / max(len(peaks), 1) + F.softplus(score[targets == 0]).mean()
    phase_loss = F.cross_entropy(
        phase.flatten(0, 1), states.flatten(), ignore_index=-1,
        weight=score.new_tensor([1.4, 1, 1]), label_smoothing=0.02,
    )
    recent_loss = F.binary_cross_entropy_with_logits(
        recent[states >= 0], ended[states >= 0].float(), pos_weight=score.new_tensor(4.0)
    )
    total = 0.65 * window + 0.7 * event + 0.75 * phase_loss + 0.4 * recent_loss
    return {
        "total": float(total),
        "window": float(window),
        "event": float(event),
        "phase": float(phase_loss),
        "recent": float(recent_loss),
    }


@torch.inference_mode()
def measure(model, tracks):
    was_training = model.training
    model.eval()
    groups = [tracks[start:start + 4] for start in range(0, len(tracks), 4)]
    values = [objective_parts(model, group) for group in groups]
    model.train(was_training)
    return {key: float(np.mean([row[key] for row in values])) for key in values[0]}


def fit_with_history(training, validation, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalForecast(False)
    averaged = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0002)

    valid_indices = np.concatenate([
        np.arange(track["start"], track["end"]) for track in validation
    ])
    valid_outcomes = np.concatenate([
        track["target"][track["target"] >= 0].numpy() for track in validation
    ])
    best_state, best_score, best_epoch = None, -np.inf, EPOCHS
    history = []

    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(training))
        groups = np.array_split(order, int(np.ceil(len(order) / 4)))
        for group in groups:
            cells = [training[index] for index in group]
            score, phase, recent = model(normalized(packed(cells, "frames"), augment=True))
            targets = packed(cells, "target", -1)
            events = packed(cells, "events", -1)
            states = packed(cells, "states", -1)
            ended = packed(cells, "recent")
            valid = targets >= 0

            window = F.binary_cross_entropy_with_logits(
                score[valid], targets[valid].float(), pos_weight=score.new_tensor(4.0)
            )
            peaks = event_peaks(score, events)
            event = F.softplus(-peaks).sum() / max(len(peaks), 1) + F.softplus(score[targets == 0]).mean()
            phase_loss = F.cross_entropy(
                phase.flatten(0, 1), states.flatten(), ignore_index=-1,
                weight=score.new_tensor([1.4, 1, 1]), label_smoothing=0.02,
            )
            recent_loss = F.binary_cross_entropy_with_logits(
                recent[states >= 0], ended[states >= 0].float(), pos_weight=score.new_tensor(4.0)
            )
            loss = 0.65 * window + 0.7 * event + 0.75 * phase_loss + 0.4 * recent_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4)
            optimizer.step()
            with torch.no_grad():
                for shadow, trained in zip(averaged.parameters(), model.parameters(), strict=True):
                    shadow.lerp_(trained, 0.1 if epoch else 0.25)

        schedule.step()
        train_loss = measure(averaged, training)
        validation_loss = measure(averaged, validation)
        row = {"epoch": epoch + 1}
        row.update({f"train_{key}_loss": value for key, value in train_loss.items()})
        row.update({f"validation_{key}_loss": value for key, value in validation_loss.items()})
        history.append(row)

        if epoch + 1 in (6, 9, 12, 15, 18, EPOCHS):
            ranking, _ = predict(averaged, validation, int(valid_indices.max()) + 1)
            validation_ap = average_precision_score(valid_outcomes, ranking[valid_indices])
            if validation_ap >= best_score + 0.006:
                best_state, best_score, best_epoch = averaged.state_dict(), validation_ap, epoch + 1
        print(
            f"epoch {epoch + 1:02d}/{EPOCHS}: "
            f"train loss {train_loss['total']:.4f}; "
            f"validation loss {validation_loss['total']:.4f}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected.")
    averaged.load_state_dict(best_state)
    return averaged.eval(), history, best_epoch, float(best_score)


def run(archive: Path, output: Path):
    tracks, rows = stage_tracks(archive)
    training_rows, validation_rows = set(), set()
    for _, train, reference, _ in split_rows(rows):
        training_rows.update(train.tolist())
        validation_rows.update(reference.tolist())
    overlap = training_rows & validation_rows
    if overlap:
        raise ValueError(f"Training and validation rows overlap ({len(overlap)} rows).")
    training = [track for track in tracks if track["start"] in training_rows]
    validation = [track for track in tracks if track["start"] in validation_rows]
    if not training or not validation:
        raise ValueError("The Swain split produced an empty training or validation set.")

    model, history, best_epoch, best_ap = fit_with_history(training, validation, SEED)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "losses.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    ax.plot(epochs, [row["train_total_loss"] for row in history], marker="o", label="Training")
    ax.plot(epochs, [row["validation_total_loss"] for row in history], marker="o", label="Validation")
    ax.axvline(best_epoch, color="#777777", linestyle="--", linewidth=1,
               label=f"Selected epoch {best_epoch} (validation AP)")
    ax.set(title="Swain early-stop model: training and validation loss",
           xlabel="Epoch", ylabel="Combined loss (lower is better)")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output / "train-validation-loss.png", dpi=180)
    plt.close(fig)

    torch.save({"weights": model.state_dict(), "selected_epoch": best_epoch,
                "validation_average_precision": best_ap}, output / "rerun_checkpoint.pt")
    report = {
        "variant": "early_stop",
        "epochs": EPOCHS,
        "selected_epoch_by_validation_average_precision": best_epoch,
        "selected_epoch_validation_average_precision": best_ap,
        "training_cells": len(training),
        "validation_cells": len(validation),
        "training_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "loss_note": "Train and validation losses are the same combined multi-task objective, measured without augmentation on the EMA model after each epoch.",
        "selection_note": "The checkpoint epoch is selected by validation average precision at epochs 6, 9, 12, 15, 18, and 20, matching the frozen early-stop model recipe.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved loss plot and per-epoch CSV to {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-loss-curves"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.output)


if __name__ == "__main__":
    main()
