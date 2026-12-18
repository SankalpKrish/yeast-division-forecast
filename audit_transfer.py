"""Check whether the fixed DetecDiv forecast transfers to Swain lab footage."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import cell_bootstrap, event_frames, measure, next_event, ranking_lift
from detecdiv import DETECDIV_MD5, Track, load_track, observed_lifespan, prepare
from forecast import FRAMES, IMAGE_SIZE, SEED, embed, resize_frames, verify_archive

SWAIN_ARCHIVE_SIZE = 2_267_665_634
SWAIN_DIRECTORY_OFFSET = 2_265_092_929
SWAIN_DIRECTORY_SHA256 = "e97819580ef7de086776e383bc6f5a9b7256e92183c1bc66ec036e39717c1a70"
SWAIN_TRACK = re.compile(r"swain_div_1/trainingdataset/timeseries/lstm_labeled_(.+)_(\d+)\.mat")
SWAIN_FRAME_MINUTES = 2.5
SWAIN_INPUT_STEP = 2
SWAIN_HORIZON = 6
WINDOWS_PER_TRACK = 12


def verify_swain_archive(path):
    # The published ZIP can be read in full or staged with byte ranges
    # containing the annotated MAT files and the original central directory.
    with path.open("rb") as stream:
        stream.seek(SWAIN_DIRECTORY_OFFSET)
        if (path.stat().st_size != SWAIN_ARCHIVE_SIZE
                or sha256(stream.read()).hexdigest() != SWAIN_DIRECTORY_SHA256):
            raise ValueError("Swain archive directory differs from the published ZIP.")


def swain_tracks(archive):
    tracks = [Track(name, match[1], int(match[2]), "swain") for name in sorted(archive.namelist())
              if (match := SWAIN_TRACK.fullmatch(name))]
    if len(tracks) != 86 or len({track.position for track in tracks}) != 3:
        raise ValueError("Expected 86 annotated tracks across three Swain position IDs.")
    return tracks


def prepare_swain(path, image_size=IMAGE_SIZE):
    verify_swain_archive(path)
    rows, videos = [], []
    counts = {}
    rng = np.random.default_rng(SEED)
    with ZipFile(path) as archive:
        for track in swain_tracks(archive):
            position, cell = track.position, track.cell
            # load_track reads the entire MAT member and checks its ZIP CRC.
            video, states = load_track(archive, track)
            start, stop = observed_lifespan(states)
            events = event_frames(states, start, stop)
            history_offsets = SWAIN_INPUT_STEP * np.arange(1 - FRAMES, 1)
            eligible = np.arange(start - history_offsets[0], stop - SWAIN_HORIZON)
            selected = np.sort(rng.choice(eligible, min(WINDOWS_PER_TRACK, len(eligible)), replace=False))
            counts.setdefault(position, {"tracks": 0, "eligible_windows": 0, "tracks_with_windows": 0})
            counts[position]["tracks"] += 1
            counts[position]["tracks_with_windows"] += int(bool(len(selected)))
            counts[position]["eligible_windows"] += len(eligible)
            for decision in selected:
                event = next_event(events, decision, SWAIN_HORIZON)
                rows.append(dict(movie=position, mother=cell, last_frame=int(decision),
                                 event=event, label=int(event >= 0)))
                videos.append(resize_frames(video[decision + history_offsets], image_size))
    return rows, np.stack(videos), counts


def fit_head(features, labels):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED,
    )).fit(features, labels)


def stage_detecdiv(archive, directory):
    import torch

    verify_archive(archive, DETECDIV_MD5)
    clips, videos = prepare(archive, 3, WINDOWS_PER_TRACK, directory)
    np.savez(directory / "window_keys.npz", split=[clip.split for clip in clips],
             movie=[clip.movie for clip in clips], mother=[clip.mother for clip in clips],
             frame=[clip.last_frame for clip in clips], label=[clip.label for clip in clips])
    torch.set_num_threads(4)
    features = embed(videos, 16, "cpu", variants=("shuffled",))["shuffled"]
    np.save(directory / "shuffled.npy", features)


def restore_head(directory, output):
    features = np.load(directory / "shuffled.npy", allow_pickle=False)
    with np.load(directory / "window_keys.npz", allow_pickle=False) as keys:
        split, movie, mother, frame, labels = (keys[k] for k in ("split", "movie", "mother", "frame", "label"))
    train = split == "train"
    model = fit_head(features[train], labels[train])
    regenerated = model.predict_proba(features[~train])[:, 1]
    lookup = {(str(p), int(c), int(f)): (s, int(y), float(score))
              for p, c, f, s, y, score in zip(movie[~train], mother[~train], frame[~train],
                                              split[~train], labels[~train], regenerated)}
    max_error = 0.0
    with (output / "local_windows.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = (row["movie"], int(row["mother"]), int(row["last_frame"]))
            partition, label, score = lookup.pop(key)
            if partition != row["split"] or label != int(row["label"]):
                raise ValueError(f"Recreated forecast window differs at {key}.")
            max_error = max(max_error, abs(score - float(row["shuffled"])))
    if lookup or max_error > 1e-5:
        raise ValueError(f"Refit did not reproduce all saved scores within 0.00001. Max error {max_error}.")

    # Rotate whole positions in the published development split only.
    development = split != "test"
    folds = {}
    for position in np.unique(movie[development]):
        holdout = movie == position
        fit = development & ~holdout
        probe = fit_head(features[fit], labels[fit])
        folds[str(position)] = {
            "training_ap": float(average_precision_score(labels[fit], probe.predict_proba(features[fit])[:, 1])),
            "held_out_ap": float(average_precision_score(labels[holdout],
                                                        probe.predict_proba(features[holdout])[:, 1])),
            "held_out_prevalence": float(labels[holdout].mean()),
            "held_out_windows": int(holdout.sum()),
        }
    return model, max_error, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swain-archive", type=Path, required=True)
    parser.add_argument("--detecdiv-archive", type=Path, help="Needed when the original embeddings are not cached.")
    parser.add_argument("--embedding-directory", type=Path, default=Path("tmp/detecdiv/audit-embedding"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/forecast-audit"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    args.embedding_directory.mkdir(parents=True, exist_ok=True)
    original_cached = all((args.embedding_directory / file).is_file() for file in ("shuffled.npy", "window_keys.npz"))
    if not args.prepare_only and not original_cached and not args.detecdiv_archive:
        parser.error("Pass --detecdiv-archive to regenerate the original embeddings from the published dataset.")
    cache = args.embedding_directory / "swain_embeddings.npz"
    if args.prepare_only or not cache.exists():
        import torch

        rows, videos, coverage = prepare_swain(args.swain_archive)
        print(f"Prepared {len(rows)} Swain clips from {sum(p['tracks'] for p in coverage.values())} tracks.",
              flush=True)
        torch.set_num_threads(4)
        features = embed(videos, 16, "cpu", variants=("shuffled",))["shuffled"]
        np.savez(cache, features=features, metadata=json.dumps([rows, coverage]))
    if args.prepare_only:
        return
    if not original_cached:
        stage_detecdiv(args.detecdiv_archive, args.embedding_directory)
    with np.load(cache, allow_pickle=False) as staged:
        features = staged["features"]
        rows, coverage = json.loads(staged["metadata"].item())

    original = json.loads((args.output / "local.json").read_text())
    threshold = original["models"]["shuffled"]["cutoff"]
    model, max_error, folds = restore_head(args.embedding_directory, args.output)
    for row, score in zip(rows, model.predict_proba(features)[:, 1], strict=True):
        row["shuffled"] = float(score)
    report = {
        "dataset": "10.5281/zenodo.7018296 (swain_div_1.zip)",
        "archive_validation": "Original central-directory SHA-256 and ZIP CRC of every annotated MAT member",
        "window_sampling": f"Up to {WINDOWS_PER_TRACK} sampled uniformly per cell track",
        "cadence_minutes": SWAIN_FRAME_MINUTES, "history_minutes": SWAIN_INPUT_STEP * (FRAMES - 1) * SWAIN_FRAME_MINUTES,
        "horizon_minutes": SWAIN_HORIZON * SWAIN_FRAME_MINUTES,
        "refit_max_abs_saved_score_error": max_error,
        "development_position_diagnostics": folds,
        "cutoff": threshold,
        "position_coverage": coverage,
        "swain": measure(rows, "shuffled", threshold, SWAIN_FRAME_MINUTES),
        "swain_ranking_lift": ranking_lift(rows, "shuffled", cell_bootstrap(rows)),
        "by_position": {position: measure([row for row in rows if row["movie"] == position],
                                          "shuffled", threshold, SWAIN_FRAME_MINUTES)
                        for position in coverage},
    }
    (args.output / "transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "swain_windows.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recreated all saved shuffled-model scores with maximum absolute error {max_error:.3g}.", flush=True)


if __name__ == "__main__":
    main()
