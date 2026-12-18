"""Use separate bud annotations to test causal growth features on Swain."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from audit import cutoff
from forecast import SEED, resize_frames
from phase_forecast import alert_budget_cutoff
from refine import write_windows
from swain_renewal import image_signals
from swain_hazard import HorizonForecast, predict as predict_horizon
from swain_sequence import CausalForecast, IMAGE_SIDE, normalized, stage_tracks
from swain_transfer import paired_event_intervals, split_rows, summarize

EPOCHS = 18
VARIANTS = ("frozen", "shape_only", "shape_fusion")


def tiles(archive, member):
    with Image.open(io.BytesIO(archive.read(member))) as image:
        info = json.loads(image.info["Description"])
        width, height = info["tilesize"]
        columns = info["layout"][1]
        source = np.asarray(image)
        return np.stack([source[y * height:(y + 1) * height, x * width:(x + 1) * width]
                         for y, x in (divmod(i, columns) for i in range(info["ntiles"]))]), info


def square_crop(values, y, x, size):
    height, width = values.shape[-2:]
    y = int(np.clip(round(y) - size // 2, 0, height - size))
    x = int(np.clip(round(x) - size // 2, 0, width - size))
    return values[..., y:y + size, x:x + size]


def shape_supervision(path):
    data = {group: ([], []) for group in ("training", "validation", "testing")}
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if "/labels/" not in member or not member.endswith(".png"):
                continue
            outlines, info = tiles(archive, member)
            masks = np.stack([binary_fill_holes(outline > 0) for outline in outlines])
            identifiers, assigned = (np.atleast_1d(info[key]).tolist() for key in ("cellLabels", "buds"))
            height, width = masks.shape[-2:]
            bodies = [(i, np.argwhere(mask).mean(axis=0)) for i, mask in enumerate(masks)
                      if mask.any() and identifiers[i] not in assigned]
            if not bodies:
                continue
            mother, (y, x) = min(bodies, key=lambda pair: np.linalg.norm(pair[1] - (height / 2, width / 2)))
            if not (0.2 * width <= x <= 0.8 * width and 0.2 * height <= y <= 0.8 * height):
                continue
            bud = assigned[mother]
            child = masks[identifiers.index(bud)] if bud > 0 and bud in identifiers else np.zeros_like(masks[mother])
            crop = round(min(height, width) * 0.68)
            raw, _ = tiles(archive, member.replace("/labels/", "/images/"))
            middle = len(raw) // 2
            if len(raw) < 3:
                continue
            stack = resize_frames(square_crop(raw[middle - 1:middle + 2], y, x, crop), IMAGE_SIDE)
            target = square_crop(np.stack((masks[mother], child)), y, x, crop)
            target = np.stack([np.asarray(Image.fromarray(mask).resize((IMAGE_SIDE, IMAGE_SIDE),
                                                                       Image.Resampling.NEAREST))
                               for mask in target])
            images, labels = data[member.split("/")[1]]
            images.append(stack)
            labels.append(target)
    return {key: (np.stack(images), np.stack(labels)) for key, (images, labels) in data.items()}


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(4, out_channels), nn.SiLU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.full = block(3, 12)
        self.down_half = block(12, 20)
        self.quarter = block(20, 28)
        self.decode_half = block(48, 20)
        self.decode_full = block(32, 12)
        self.out = nn.Conv2d(12, 2, 1)

    def forward(self, images):
        full = self.full(images)
        half = self.down_half(F.max_pool2d(full, 2))
        quarter = self.quarter(F.max_pool2d(half, 2))
        up = self.decode_half(torch.cat((F.interpolate(quarter, scale_factor=2, mode="bilinear",
                                                       align_corners=False), half), dim=1))
        return self.out(self.decode_full(torch.cat((F.interpolate(up, scale_factor=2, mode="bilinear",
                                                                  align_corners=False), full), dim=1)))


def augment(images, labels):
    n = len(images)
    for axis in (-1, -2):
        flip = torch.rand(n, 1, 1, 1) < 0.5
        images = torch.where(flip, images.flip(axis), images)
        labels = torch.where(flip, labels.flip(axis), labels)
    angle = (torch.rand(n) - 0.5) * 0.65
    zoom = 0.75 + 0.55 * torch.rand(n)
    x, y = angle.cos() * zoom, angle.sin() * zoom
    dx, dy = (0.18 * (torch.rand(2, n) - 0.5))
    affine = torch.stack((x, -y, dx, y, x, dy), dim=1).reshape(n, 2, 3)
    grid = F.affine_grid(affine, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    labels = F.grid_sample(labels, grid, mode="nearest", align_corners=False)
    return images * (0.8 + 0.4 * torch.rand(n, 3, 1, 1)) + 0.22 * (torch.rand(n, 1, 1, 1) - 0.5), labels


@torch.inference_mode()
def masks(model, frames):
    model.eval()
    output = []
    for start in range(0, len(frames), 64):
        x = normalized(torch.as_tensor(frames[start:start + 64]))
        logits = model(x)
        flipped = model(x.flip(-1)).flip(-1)
        output.append(((logits + flipped) / 2).sigmoid().numpy())
    return np.concatenate(output)


def dice(candidate, expected):
    joint = np.count_nonzero(candidate & expected, axis=(0, 2, 3))
    return (2 * joint / (candidate.sum(axis=(0, 2, 3)) + expected.sum(axis=(0, 2, 3)))).tolist()


def train_shape(archive, output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    groups = shape_supervision(archive)
    source, labels = groups["training"]
    model = ShapeNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0002)
    best, best_epoch = -np.inf, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in np.array_split(rng.permutation(len(source)), int(np.ceil(len(source) / 32))):
            x, y = augment(normalized(torch.from_numpy(source[ids])), torch.from_numpy(labels[ids]).float())
            score = model(x)
            prob = score.sigmoid()
            soft_dice = (2 * (prob * y).sum((0, 2, 3)) + 1) / ((prob + y).sum((0, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(score, y, pos_weight=score.new_tensor([1.5, 4])[:, None, None])
            optimizer.zero_grad(set_to_none=True)
            (loss + (1 - soft_dice.mean())).backward()
            optimizer.step()
        schedule.step()
        if epoch % 3 == 0:
            held_frames, held_labels = groups["validation"]
            quality = float(np.mean(dice(masks(model, held_frames) >= 0.5, held_labels)))
            print(f"Shape model epoch {epoch}: validation Dice {quality:.3f}.", flush=True)
            if quality > best:
                best, best_epoch = quality, epoch
                torch.save({"weights": model.state_dict()}, output / "shape_model.pt")
    model.load_state_dict(torch.load(output / "shape_model.pt", map_location="cpu", weights_only=True)["weights"])
    test_frames, test_labels = groups["testing"]
    (output / "shape_training.json").write_text(json.dumps({
        "images": {name: len(group[0]) for name, group in groups.items()},
        "epoch": best_epoch, "validation_mean_dice": best,
        "test_dice_mother_bud": dice(masks(model, test_frames) >= 0.5, test_labels),
    }, indent=2, allow_nan=False) + "\n")


def trailing(x, width):
    total = np.r_[0., np.cumsum(x)]
    end = np.arange(1, len(total))
    start = np.maximum(0, end - width)
    return (total[end] - total[start]) / (end - start)


def shape_features(model, cells, count, extended=False):
    output = np.empty((count, 21 if extended else 13))
    for cell in cells:
        shape = masks(model, cell["frames"])
        mother, bud = shape.mean(axis=(2, 3)).T
        timeline = np.arange(len(bud))
        mother, bud = trailing(mother, 3), trailing(bud, 3)
        short, long = np.maximum(0, timeline - 4), np.maximum(0, timeline - 10)
        bd, md = bud - bud[short], mother - mother[short]
        size_ratio = bud / np.maximum(mother + bud, 0.03)
        features = np.column_stack((
            mother, bud, size_ratio, bd, md, bd - md,
            bud - bud[long], mother - mother[long],
            bd - bd[short], md - md[short],
            trailing(bud, 12), trailing(mother, 12), size_ratio - size_ratio[long],
        ))
        if extended:
            bud_volume = bud ** 1.5
            mother_volume = mother ** 1.5
            bud_growth = trailing(bud_volume - bud_volume[short], 3)
            mother_growth = trailing(mother_volume - mother_volume[short], 3)
            past_peak = np.array([bud_growth[max(0, i - 16):i + 1].max() for i in timeline])
            prior_max = np.array([bud[max(0, i - 30):i + 1].max() for i in timeline])
            features = np.column_stack((
                features, bud_volume, mother_volume, bud_growth, mother_growth,
                bud_growth - mother_growth, bud_growth - past_peak,
                bud / np.maximum(prior_max, 0.02), trailing(size_ratio, 20),
            ))
        output[cell["start"]:cell["end"]] = features[cell["target"] >= 0]
    return output


def run(archive, checkpoint_dir, output, hazard=False, extended=False):
    net = ShapeNet()
    net.load_state_dict(torch.load(output / "shape_model.pt", map_location="cpu", weights_only=True)["weights"])
    tracks, rows = stage_tracks(archive)
    image_features = shape_features(net, tracks, len(rows), extended)
    outcomes = np.array([row["label"] for row in rows], dtype=bool)
    folds = {}
    for view, train, reference, test in split_rows(rows):
        model = HorizonForecast() if hazard else CausalForecast()
        model.load_state_dict(torch.load(checkpoint_dir / f"{view}.pt", map_location="cpu", weights_only=True)["weights"])
        model.eval()
        refs, heldout = set(reference.tolist()), set(test.tolist())
        if hazard:
            image_scores = logit(np.clip(predict_horizon(model, tracks, len(rows)), 1e-5, 1 - 1e-5))
        else:
            signals = image_signals(model, tracks)
            image_scores = np.full(len(rows), np.nan)
            for cell in tracks:
                raw = signals[cell["start"]][0]
                image_scores[cell["start"]:cell["end"]] = raw[cell["target"] >= 0]
        # The shape-only learner sees only manually labeled masks and Swain training cells.
        shape_probe = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=7, min_samples_leaf=90,
                                                     l2_regularization=8, random_state=SEED, early_stopping=False)
        shape_probe.fit(image_features[train], outcomes[train])
        shape_score = shape_probe.predict_proba(image_features)[:, 1]
        fusion_x = np.column_stack((image_scores, logit(np.clip(shape_score, 1e-5, 1 - 1e-5))))
        fusion = make_pipeline(StandardScaler(), LogisticRegression(C=0.03))
        fusion.fit(fusion_x[reference], outcomes[reference])
        folds[view] = {}
        for name, values in zip(VARIANTS, (1 / (1 + np.exp(-image_scores)), shape_score,
                                            fusion.predict_proba(fusion_x)[:, 1]), strict=True):
            calibrator, test_scores = values[reference], values[test]
            modes = {"matched": cutoff(outcomes[test], test_scores),
                     "reference": alert_budget_cutoff(calibrator),
                     "labeled_reference": cutoff(outcomes[reference], calibrator)}
            for i, score in zip(test, test_scores, strict=True):
                rows[i][name] = float(score)
                for method, threshold in modes.items():
                    rows[i][f"{name}_{method}"] = float(score) - threshold
            folds[view][name] = {"ap": float(average_precision_score(outcomes[test], test_scores)),
                                 "train_ap": float(average_precision_score(outcomes[train], values[train])),
                                 "cutoffs": modes}
        print(view, {name: round(row["ap"], 3) for name, row in folds[view].items()}, flush=True)
    report = {
        "folds": folds, "hazard": hazard, "extended": extended,
        "mean_heldout_ap": {name: float(np.mean([fold[name]["ap"] for fold in folds.values()])) for name in VARIANTS},
        "matched_10_percent_false_alarm": summarize(rows, VARIANTS, "matched"),
        "unlabeled_reference_alert_budget": summarize(rows, VARIANTS, "reference"),
        "labeled_reference_false_alarm_budget": summarize(rows, VARIANTS, "labeled_reference"),
        "event_recall_change_95_interval": paired_event_intervals(rows, VARIANTS[1:]),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("train", "evaluate", "both"))
    parser.add_argument("--shape-archive", type=Path, default=Path("tmp/detecdiv/baby/segmentation.zip"))
    parser.add_argument("--archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--checkpoints", type=Path, default=Path("yeast_video/results/swain-sequence-early"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/swain-shape"))
    parser.add_argument("--shape-checkpoint", type=Path)
    parser.add_argument("--hazard", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.step in ("train", "both"):
        train_shape(args.shape_archive, args.output)
    if args.step in ("evaluate", "both"):
        if args.shape_checkpoint is not None:
            import shutil

            shutil.copyfile(args.shape_checkpoint, args.output / "shape_model.pt")
        run(args.archive, args.checkpoints, args.output, args.hazard, args.extended)


if __name__ == "__main__":
    main()
