"""Train a compact forecast model with supervision from visible bud stages."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from audit import cutoff, measure
from audit_transfer import fit_head
from forecast import FRAMES, SEED, embed, resize_frames
from phase_data import SIZE, stage_data
from refine import AGE_BOUNDARY, AUDIT, baseline_from_csv, diagnostic, evaluate_rows, write_windows


ALERT_BUDGET = 0.10


class PhaseForecast(nn.Module):
    """Use a shared image encoder to infer phase throughout the input history."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.GroupNorm(2, 8), nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.phase = nn.Linear(32, 3)
        self.forecast = nn.Sequential(nn.Dropout(0.25), nn.Linear(102, 24), nn.SiLU(), nn.Linear(24, 1))

    def forecast_history(self, latent):
        phase = self.phase(latent)
        probabilities = phase.softmax(dim=-1)
        context = torch.cat((latent[:, -1], latent.mean(dim=1), latent[:, -1] - latent[:, 0],
                             probabilities[:, -1], probabilities.mean(dim=1)), dim=1)
        return self.forecast(context).squeeze(-1), phase

    def forward(self, clip):
        batch, frames = clip.shape[:2]
        latent = self.encoder(clip.reshape(batch * frames, 1, SIZE, SIZE)).reshape(batch, frames, 32)
        return self.forecast_history(latent)


def pixels(frames, augment=False):
    values = torch.from_numpy(frames).float().div(127.5).sub_(1)
    if augment:
        shape = (len(values), 1, 1, 1)
        values = torch.where(torch.rand(shape) < 0.5, values.flip(-1), values)
        values = torch.where(torch.rand(shape) < 0.2, values.flip(-2), values)
        values = values * (0.8 + 0.4 * torch.rand(shape)) + (0.4 * torch.rand(shape) - 0.2)
        dy, dx = torch.randint(-2, 3, (2,)).tolist()
        values = F.pad(values, (2, 2, 2, 2), mode="reflect")[..., 2 + dy:2 + dy + SIZE, 2 + dx:2 + dx + SIZE]
    return values


def predict(model, frames, batch_size=96):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            scores, _ = model(pixels(frames[start:start + batch_size]))
            probabilities.append(scores.sigmoid().numpy())
    return np.concatenate(probabilities)


def alert_budget_cutoff(scores):
    """Set an alert budget from scores on unlabeled reference clips."""
    descending = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if not len(descending):
        raise ValueError("At least one reference score is required for calibration.")
    return float(np.nextafter(descending[int(ALERT_BUDGET * len(descending))], np.inf))


def replay_new_setup(rows, scores, frame_minutes):
    positions = np.array([row["movie"] for row in rows])
    cutoffs = {}
    replay = [row.copy() for row in rows]
    for position in np.unique(positions):
        reference, test = positions != position, positions == position
        threshold = alert_budget_cutoff(scores[reference])
        cutoffs[str(position)] = {"cutoff": threshold, "unlabeled_reference_windows": int(reference.sum())}
        for row_id in np.flatnonzero(test):
            replay[row_id]["margin"] = float(scores[row_id]) - threshold
    result = measure(replay, "margin", 0, frame_minutes)
    # Scores from different reference thresholds have no common ranking.
    del result["average_precision"]
    return {"threshold_rule": "Top 10% of unlabeled reference scores from other views on this setup",
            "views": cutoffs, **result}


def training_data(original, extra):
    train_rows = [row for data in (original, extra) for row in data["rows"] if row["split"] == "train"]
    stacks = []
    for data in (original, extra):
        mask = [row["split"] == "train" for row in data["rows"]]
        stacks.append((data["frames"][mask], data["phases"][mask]))
    clips, phases = (np.concatenate(items) for items in zip(*stacks))
    return train_rows, clips, phases


def row_labels(rows):
    return np.array([row["label"] for row in rows], dtype=bool)


def train_model(original, extra, epochs, output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = PhaseForecast()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    train_rows, frames, phases = training_data(original, extra)
    label = row_labels(train_rows)
    older = np.array([row["prior_boundaries"] >= AGE_BOUNDARY for row in train_rows])
    supplemental = np.array([row["movie"].startswith("60x_") for row in train_rows])
    weights = torch.tensor(np.where(supplemental, 2, 1), dtype=torch.float32)
    positives = torch.from_numpy(label)
    positive_weight = weights[~positives].sum() / weights[positives].sum()
    phase_weight = torch.from_numpy((1 / np.sqrt(np.bincount(phases.ravel(), minlength=3))).astype(np.float32))
    validation = [row["split"] == "validation" for row in original["rows"]]
    val_frames = original["frames"][validation]
    val_rows = [row for row in original["rows"] if row["split"] == "validation"]
    val_y = row_labels(val_rows)
    val_age = np.array([row["prior_boundaries"] >= AGE_BOUNDARY for row in val_rows])
    best_score = -np.inf
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(frames))
        losses = []
        for batch_start in range(0, len(order), 64):
            batch = order[batch_start:batch_start + 64]
            forecast, phase_logits = model(pixels(frames[batch], augment=True))
            y = torch.from_numpy(label[batch]).float()
            prediction_loss = F.binary_cross_entropy_with_logits(forecast, y, pos_weight=positive_weight,
                                                                 weight=weights[batch])
            stage_loss = F.cross_entropy(phase_logits.flatten(0, 1), torch.from_numpy(phases[batch]).long().flatten(),
                                         weight=phase_weight)
            earlier = ~label[batch] & ~older[batch]
            later = ~label[batch] & older[batch]
            score = forecast.sigmoid()
            age_penalty = ((score[earlier].mean() - score[later].mean()).square()
                           if earlier.any() and later.any() else score.new_zeros(()))
            loss = prediction_loss + 0.6 * stage_loss + 3 * age_penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        val_scores = predict(model, val_frames)
        metrics = diagnostic(val_y, val_scores, val_age)
        metrics.update(epoch=epoch, loss=float(np.mean(losses)))
        selection_score = metrics["ap"] - 0.5 * abs(metrics["age_fpr_gap"])
        history.append(metrics)
        print(f"Epoch {epoch}/{epochs}. Loss {metrics['loss']:.3f}, validation AP {metrics['ap']:.3f}, "
              f"validation age gap {metrics['age_fpr_gap']:+.3f}.", flush=True)
        if selection_score > best_score:
            best_score = selection_score
            torch.save({"weights": model.state_dict(), "epoch": epoch, "cutoff": cutoff(val_y, val_scores)},
                       output / "phase_model.pt")
    (output / "phase_training.json").write_text(json.dumps({
        "training_windows": len(train_rows), "training_tracks": len({(r["movie"], r["mother"]) for r in train_rows}),
        "supplemental_training_windows": int(supplemental.sum()),
        "validation_windows": len(val_rows), "epochs": history,
        "selection": "Best validation average precision minus half the absolute age false-alarm gap.",
    }, indent=2, allow_nan=False) + "\n")


def load_data(path, columns):
    with np.load(path, allow_pickle=False) as cache:
        return {"rows": json.loads(cache["metadata"].item()), **{column: cache[column] for column in columns}}


def evaluate_model(original, extra, swain, embedding_dir, output):
    state = torch.load(output / "phase_model.pt", map_location="cpu", weights_only=True)
    model = PhaseForecast()
    model.load_state_dict(state["weights"])
    old_cutoff = json.loads((AUDIT / "local.json").read_text())["models"]["shuffled"]["cutoff"]
    thresholds = old_cutoff, state["cutoff"]
    report = {"epoch": state["epoch"], "thresholds": {"original": old_cutoff, "phase": state["cutoff"]}}
    for name, partition in (("validation", "validation"), ("detecdiv_test", "test")):
        mask = [row["split"] == partition for row in original["rows"]]
        rows = [row for row in original["rows"] if row["split"] == partition]
        scores = baseline_from_csv(rows, AUDIT / "local_windows.csv"), predict(model, original["frames"][mask])
        report[name] = evaluate_rows(rows, scores, thresholds, 5, check_age=True)
        if partition == "test":
            write_windows(output / "phase_detecdiv_test.csv", rows)
    rows = swain["rows"]
    scores = baseline_from_csv(rows, AUDIT / "swain_windows.csv"), predict(model, swain["frames"])
    report["swain_test"] = evaluate_rows(rows, scores, thresholds, 2.5)
    report["swain_test"]["unlabeled_calibration"] = {
        name: replay_new_setup(rows, score, 2.5) for name, score in zip(("original", "refined"), scores)
    }
    write_windows(output / "phase_swain_test.csv", rows)

    # Score two 60× views that were absent from every training and validation step.
    legacy_cache = embedding_dir / "phase_60x_baseline.npy"
    if not legacy_cache.is_file():
        embeddings = embed(extra["legacy"], 16, "cpu", variants=("shuffled",))["shuffled"]
        np.save(legacy_cache, embeddings)
    with np.load(embedding_dir / "window_keys.npz", allow_pickle=False) as keys:
        train, labels = keys["split"] == "train", keys["label"]
    original_embeddings = np.load(embedding_dir / "shuffled.npy", allow_pickle=False)
    original_head = fit_head(original_embeddings[train], labels[train])
    holdout = [row["split"] == "test" for row in extra["rows"]]
    new_rows = [row for row in extra["rows"] if row["split"] == "test"]
    scores = (original_head.predict_proba(np.load(legacy_cache, allow_pickle=False))[:, 1],
              predict(model, extra["frames"][holdout]))
    report["fresh_60x_test"] = evaluate_rows(new_rows, scores, thresholds, 5)
    report["fresh_60x_test"]["unlabeled_calibration"] = {
        name: replay_new_setup(new_rows, score, 5) for name, score in zip(("original", "refined"), scores)
    }
    write_windows(output / "phase_60x_test.csv", new_rows)
    (output / "phase_evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote phase model evaluation on the three test sets.", flush=True)


def clip_scores(model, path):
    source = np.load(path, allow_pickle=False, mmap_mode="r")
    if source.ndim != 4 or source.shape[1] != FRAMES or not len(source) or source.dtype != np.uint8:
        raise ValueError("Expected a nonempty uint8 NPY array of grayscale clips with shape (N, 8, height, width).")
    for start in range(0, len(source), 96):
        frames = np.stack([resize_frames(clip, SIZE) for clip in source[start:start + 96]])
        yield from predict(model, frames)


def predict_file(path, destination, checkpoint, calibration_clips=None):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PhaseForecast()
    model.load_state_dict(state["weights"])
    threshold = state["cutoff"]
    if calibration_clips is not None:
        threshold = alert_budget_cutoff(list(clip_scores(model, calibration_clips)))
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("clip", "score", "alert"))
        for index, score in enumerate(clip_scores(model, path)):
            writer.writerow((index, float(score), int(float(score) >= threshold)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "train", "evaluate", "predict"))
    parser.add_argument("--archives", type=Path, default=Path("tmp/detecdiv"))
    parser.add_argument("--archive-60x", type=Path, help="The official div_n60b_1.zip or its staged track ranges.")
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/refinement"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--clips", type=Path, help="Raw grayscale .npy clips, with frames spaced five minutes apart.")
    parser.add_argument("--predictions", type=Path, help="CSV destination for new predictions.")
    parser.add_argument("--calibration-clips", type=Path, help="Unlabeled reference windows from the same setup.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.step == "predict":
        if not args.clips or not args.predictions:
            parser.error("Prediction requires --clips and --predictions.")
        predict_file(args.clips, args.predictions, args.output / "phase_model.pt", args.calibration_clips)
        return
    cache = args.archives / "phase-cache"
    embedding_dir = args.archives / "audit-embedding"
    cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.step == "prepare":
        stage_data(cache, args.archives / "lifespanAnnotation.zip",
                   args.archive_60x or args.archives / "detecdiv-60x-timeseries.zip",
                   args.archives / "swain_timeseries.zip", embedding_dir)
        return
    extra_columns = ("frames", "phases") if args.step == "train" else ("frames", "legacy")
    original = load_data(cache / "original.npz", ("frames", "phases") if args.step == "train" else ("frames",))
    extra = load_data(cache / "60x.npz", extra_columns)
    if args.step == "train":
        train_model(original, extra, args.epochs, args.output)
    else:
        evaluate_model(original, extra, load_data(cache / "swain.npz", ("frames",)), embedding_dir, args.output)


if __name__ == "__main__":
    main()
