"""Stage annotated microscopy windows for the cell-cycle forecasting model."""

from collections import defaultdict
from hashlib import sha256
import json
import re
from zipfile import ZipFile

import numpy as np

from audit import event_frames, next_event
from audit_transfer import prepare_swain
from detecdiv import DETECDIV_MD5, Track, load_track, observed_lifespan, recording_split
from forecast import FRAMES, SEED, resize_frames, verify_archive


SIZE = 40
TRAIN_WINDOWS = 48
BENCHMARK_WINDOWS = 12
ARCHIVE_60X_BYTES = 16_098_459_278
DIRECTORY_60X = 16_096_166_619
DIRECTORY_60X_HASH = "e9703fb814db90ffa7b4a66d070307e85d791d4c1f11e0c220b12c9e240a2049"
TRACK_60X = re.compile(r"div_n60b_1/trainingdataset/timeseries/lstm_labeled_.+_(Pos\d+_\d+)_(\d+)\.mat")
HOLDOUT_60X = {"Pos4_5", "Pos5_6"}


def stage_tracks(archive, tracks, split, sampled, stage_legacy_video=False):
    rows, frames, phases, legacy = [], [], [], []
    rng = np.random.default_rng(SEED)
    for track in tracks:
        images, states = load_track(archive, track)
        start, stop = observed_lifespan(states)
        events = event_frames(states, start, stop)
        candidates = np.arange(start + FRAMES - 1, stop - 3)
        partition = split[track.position]
        key = track.position, track.cell
        amount = TRAIN_WINDOWS if partition == "train" else BENCHMARK_WINDOWS
        decisions = sampled.pop(key) if key in sampled else np.sort(
            rng.choice(candidates, size=min(amount, len(candidates)), replace=False)
        )
        for frame in decisions:
            if not start + FRAMES - 1 <= frame < stop - 3:
                raise ValueError(f"Invalid forecast window in {track.member} at {frame}.")
            event = next_event(events, frame, 3)
            history = slice(frame + 1 - FRAMES, frame + 1)
            rows.append(dict(movie=track.position, mother=track.cell, last_frame=int(frame), split=partition,
                             event=event, label=int(event >= 0),
                             prior_boundaries=int(np.searchsorted(events, frame, side="right"))))
            frames.append(resize_frames(images[history], SIZE))
            phases.append(states[history] - 1)
            if stage_legacy_video and partition == "test":
                legacy.append(resize_frames(images[history]))
    if sampled:
        raise ValueError("Some benchmark windows were missing from the source tracks.")
    return rows, np.stack(frames), np.stack(phases), np.stack(legacy) if legacy else None


def stage_original(path, embedding_dir):
    verify_archive(path, DETECDIV_MD5)
    sampled = defaultdict(list)
    with np.load(embedding_dir / "window_keys.npz", allow_pickle=False) as keys:
        for position, cell, frame, split in zip(keys["movie"], keys["mother"], keys["frame"], keys["split"]):
            if split != "train":
                sampled[position, cell].append(frame)
    with ZipFile(path) as archive:
        tracks, split = recording_split(archive)
        return stage_tracks(archive, tracks, split, sampled)


def verify_60x_archive(path):
    with path.open("rb") as stream:
        stream.seek(DIRECTORY_60X)
        if (path.stat().st_size != ARCHIVE_60X_BYTES
                or sha256(stream.read()).hexdigest() != DIRECTORY_60X_HASH):
            raise ValueError("The 60× archive central directory does not match the published release.")
def tracks_60x(archive):
    tracks = [Track(name, "60x_" + match[1], int(match[2]), "60x") for name in sorted(archive.namelist())
              if (match := TRACK_60X.fullmatch(name))]
    if len(tracks) != 45 or len({track.position for track in tracks}) != 4:
        raise ValueError("Expected all 45 annotated 60× tracks from four microscope views.")
    split = {track.position: "test" if track.position.removeprefix("60x_") in HOLDOUT_60X else "train"
             for track in tracks}
    return tracks, split


def stage_60x(path):
    verify_60x_archive(path)
    with ZipFile(path) as archive:
        tracks, split = tracks_60x(archive)
        return stage_tracks(archive, tracks, split, {}, stage_legacy_video=True)


def stage_data(cache, original, extra, swain, embedding_dir):
    if not (cache / "original.npz").exists():
        rows, frames, phases, _ = stage_original(original, embedding_dir)
        np.savez(cache / "original.npz", metadata=json.dumps(rows), frames=frames, phases=phases)
        print(f"Prepared {len(rows)} original DetecDiv windows.", flush=True)
    if extra is not None and not (cache / "60x.npz").exists():
        rows, frames, phases, legacy = stage_60x(extra)
        np.savez(cache / "60x.npz", metadata=json.dumps(rows), frames=frames, phases=phases, legacy=legacy)
        print(f"Prepared {len(rows)} 60× windows, with {len(legacy)} held out.", flush=True)
    if swain is not None and not (cache / "swain.npz").exists():
        rows, frames, _ = prepare_swain(swain, SIZE)
        np.savez(cache / "swain.npz", metadata=json.dumps(rows), frames=frames)
        print(f"Prepared {len(rows)} Swain windows.", flush=True)
