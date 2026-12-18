"""Learn to distinguish imminent Swain events from events outside the 15-minute horizon."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F

from audit import cutoff
from forecast import SEED
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_horizon import LEAD_EDGES, observed_leads
from swain_sequence import CausalForecast, event_peaks, normalized, packed, stage_tracks
from swain_transfer import paired_event_intervals, split_rows, summarize

EPOCHS = 10
METHOD = "hazard"


class HorizonForecast(CausalForecast):
    def __init__(self):
        super().__init__()
        self.timing = nn.Sequential(nn.Dropout(0.25), nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 6))

    def forward(self, video):
        hidden = self.encode(video)
        phase = self.phase(hidden)
        current = self.recent(hidden)
        physical = torch.cat((hidden, phase.softmax(dim=-1)), dim=-1)
        inherited = self.forecast(physical)
        timing = self.timing(torch.cat((physical, current.sigmoid()), dim=-1))
        imminent = timing[..., :3] + 0.65 * inherited
        later = timing[..., 3:]
        bins = torch.cat((imminent, later), dim=-1)
        on_time = torch.logsumexp(imminent, dim=-1) - torch.logsumexp(later, dim=-1)
        return on_time, bins, phase, current.squeeze(-1)


def stage_targets(tracks, leads, complete, rows):
    category = np.searchsorted(LEAD_EDGES, leads, side="left")
    for track in tracks:
        start, end = track["start"], track["end"]
        observed = track["target"] >= 0
        classes = np.full(len(observed), -1, dtype=np.int64)
        known = complete[start:end]
        classes[observed] = np.where(known, category[start:end], -1)
        track["timing"] = torch.from_numpy(classes)
        # Training-only weights for alerts that arrive just after or too early.
        near = np.zeros(len(observed), dtype=bool)
        near[observed] = (leads[start:end] > 6) & (leads[start:end] <= 12)
        recent = track["recent"].numpy()
        after = np.r_[np.zeros(2, dtype=int), recent[:-2]] > 0
        track["hard_negative"] = torch.from_numpy(near | after)
        if end - start != int(observed.sum()) or rows[start]["event"] != int(track["events"][observed][0]):
            raise ValueError("A timing target is not aligned to its causal Swain window.")


@torch.inference_mode()
def predict(model, tracks, length):
    scores = np.full(length, np.nan)
    for start in range(0, len(tracks), 8):
        group = tracks[start:start + 8]
        frames = normalized(packed(group, "frames"))
        video_score = model(frames)[0]
        flipped_score = model(frames.flip(-1))[0]
        for i, track in enumerate(group):
            usable = track["target"] >= 0
            scores[track["start"]:track["end"]] = (
                (video_score[i, :len(usable)][usable] + flipped_score[i, :len(usable)][usable]) * 0.5
            ).sigmoid().numpy()
    return scores


def fit(training, validation, weights, seed, head_only=False, protect_image_features=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = HorizonForecast()
    missing, extra = model.load_state_dict(weights, strict=False)
    if set(missing) != {"timing.1.weight", "timing.1.bias", "timing.3.weight", "timing.3.bias"} or extra:
        raise ValueError("The base checkpoint must contain exactly the inherited causal forecast weights.")
    if head_only:
        model.requires_grad_(False)
        model.timing.requires_grad_(True)
    if protect_image_features:
        model.encoder.requires_grad_(False)
        model.temporal[:3].requires_grad_(False)
        model.phase.requires_grad_(False)
        model.recent.requires_grad_(False)
        model.forecast.requires_grad_(False)
    average = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 0.00015},
        {"params": model.temporal.parameters(), "lr": 0.00025},
        {"params": (*model.phase.parameters(), *model.recent.parameters(), *model.forecast.parameters()), "lr": 0.00025},
        {"params": model.timing.parameters(), "lr": 0.0012},
    ], weight_decay=0.025)
    indices = np.concatenate([np.arange(track["start"], track["end"]) for track in validation])
    outcomes = np.concatenate([track["target"][track["target"] >= 0].numpy() for track in validation])
    best, best_ap, best_epoch = None, -np.inf, 0
    for epoch in range(EPOCHS):
        if head_only:
            model.timing.train()
        else:
            model.train()
        order = rng.permutation(len(training))
        for step in np.array_split(order, int(np.ceil(len(order) / 4))):
            batch = [training[index] for index in step]
            score, timing, phase, recent = model(normalized(packed(batch, "frames"), augment=True))
            labels = packed(batch, "target", -1)
            groups = packed(batch, "events", -1)
            times = packed(batch, "timing", -1)
            phases = packed(batch, "states", -1)
            last_event = packed(batch, "recent")
            hard = packed(batch, "hard_negative")
            known = labels >= 0
            negative = labels == 0
            sample_weight = 1 + 0.35 * hard[known].float() * negative[known].float()
            window_loss = F.binary_cross_entropy_with_logits(score[known], labels[known].float(),
                                                            weight=sample_weight, pos_weight=score.new_tensor(3.2))
            peaks = event_peaks(score, groups)
            event_loss = F.softplus(-peaks).sum() / max(len(peaks), 1) + F.softplus(score[negative]).mean()
            time_loss = F.cross_entropy(timing.flatten(0, 1), times.flatten(), ignore_index=-1, label_smoothing=0.02)
            phase_loss = F.cross_entropy(phase.flatten(0, 1), phases.flatten(), ignore_index=-1, label_smoothing=0.02)
            last_loss = F.binary_cross_entropy_with_logits(recent[phases >= 0], last_event[phases >= 0].float(),
                                                          pos_weight=score.new_tensor(4))
            loss = 0.7 * window_loss + 0.6 * event_loss + 0.85 * time_loss + 0.3 * phase_loss + 0.25 * last_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4)
            optimizer.step()
            with torch.no_grad():
                for shadow, learned in zip(average.parameters(), model.parameters(), strict=True):
                    shadow.lerp_(learned, 0.12 if epoch else 0.25)
        if epoch + 1 in (3, 5, 7, EPOCHS):
            validation_scores = predict(average.eval(), validation, int(indices.max()) + 1)
            ap = average_precision_score(outcomes, validation_scores[indices])
            if ap >= best_ap + 0.005:
                best, best_ap, best_epoch = deepcopy(average.state_dict()), ap, epoch + 1
    average.load_state_dict(best)
    return average.eval(), best_epoch


def run(archive, checkpoints, baseline, output, head_only=False, protect_image_features=False):
    tracks, rows = stage_tracks(archive)
    leads, complete = observed_leads(archive, rows)
    stage_targets(tracks, leads, complete, rows)
    labels = np.array([row["label"] for row in rows], dtype=bool)
    events = {}
    for row in rows:
        events[row["movie"], row["mother"], row["last_frame"]] = row
    with baseline.open(newline="") as stream:
        for previous in csv.DictReader(stream):
            row = events[previous["movie"], int(previous["mother"]), int(previous["last_frame"])]
            row["frozen_matched"] = float(previous["early_stop_matched"])
    output.mkdir(parents=True, exist_ok=True)
    folds = {}
    for iteration, (view, train, reference, test) in enumerate(split_rows(rows)):
        saved = torch.load(checkpoints / f"{view}.pt", map_location="cpu", weights_only=True)
        train_indices, ref_indices = set(train.tolist()), set(reference.tolist())
        training = [track for track in tracks if track["start"] in train_indices]
        validation = [track for track in tracks if track["start"] in ref_indices]
        model, epoch = fit(training, validation, saved["weights"], SEED + iteration,
                           head_only, protect_image_features)
        scores = predict(model, tracks, len(rows))
        limits = {"matched": cutoff(labels[test], scores[test]),
                  "reference": alert_budget_cutoff(scores[reference]),
                  "labeled_reference": cutoff(labels[reference], scores[reference])}
        for index in test:
            rows[index][METHOD] = float(scores[index])
            for mode, threshold in limits.items():
                rows[index][f"{METHOD}_{mode}"] = float(scores[index]) - threshold
        folds[view] = {"train_ap": float(average_precision_score(labels[train], scores[train])),
                       "heldout_ap": float(average_precision_score(labels[test], scores[test])),
                       "epoch": epoch, "cutoffs": limits}
        torch.save({"weights": model.state_dict(), "view": view, "cutoffs": limits, "head_only": head_only,
                    "protect_image_features": protect_image_features}, output / f"{view}.pt")
        print(f"{view}: selected epoch {epoch}, held-out AP {folds[view]['heldout_ap']:.3f}.", flush=True)
    report = {
        "folds": folds,
        "head_only": head_only, "protect_image_features": protect_image_features,
        "mean_heldout_ap": float(np.mean([fold["heldout_ap"] for fold in folds.values()])),
        "matched_10_percent_false_alarm": summarize(rows, ("frozen", METHOD), "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, (METHOD,), "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, (METHOD,), "labeled_reference"),
        "event_recall_change_95_interval": paired_event_intervals(rows, (METHOD,)),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoints", type=Path, default=Path("yeast_video/results/swain-sequence-early"))
    parser.add_argument("--baseline", type=Path, default=Path("yeast_video/results/swain-release/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-hazard"))
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--protect-image-features", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive, args.checkpoints, args.baseline, args.output, args.head_only, args.protect_image_features)


if __name__ == "__main__":
    main()
