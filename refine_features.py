"""Build per-window image summaries and training-only nuisance metadata."""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit import event_frames, next_event
from audit_transfer import prepare_swain
from detecdiv import DETECDIV_MD5, load_track, observed_lifespan, recording_split
from forecast import FRAMES, IMAGE_SIZE, resize_frames, verify_archive

GRID = 14
PATCH = IMAGE_SIZE // GRID
AXIS = np.arange(GRID) - (GRID - 1) / 2
RADIUS = np.hypot(AXIS[:, None], AXIS[None, :])
REGIONS = (RADIUS < 3, (RADIUS >= 3) & (RADIUS < 5.5), RADIUS >= 5.5)


def image_features(video):
    """Summarize appearance and change using only the eight past images."""
    grid = video.reshape(FRAMES, GRID, PATCH, GRID, PATCH).mean(axis=(2, 4)).astype(np.float32)
    grid -= grid.mean(axis=(1, 2), keepdims=True)
    grid /= np.maximum(grid.std(axis=(1, 2), keepdims=True), 1)
    vertical, horizontal = np.gradient(grid, axis=(1, 2))
    edges = np.hypot(vertical, horizontal)
    motion = np.abs(np.diff(grid, axis=0))
    regions = []
    for region in REGIONS:
        traces = np.column_stack((grid[:, region].mean(axis=1), grid[:, region].std(axis=1),
                                  edges[:, region].mean(axis=1), edges[:, region].std(axis=1)))
        amounts = motion[:, region].mean(axis=1)
        regions.append(np.r_[traces[-1], traces.mean(axis=0), traces.std(axis=0),
                             amounts[-1], amounts.mean(), amounts.max()])
    return np.concatenate(regions)


def stage_local(path: Path, embedding_dir: Path):
    verify_archive(path, DETECDIV_MD5)
    with np.load(embedding_dir / "window_keys.npz", allow_pickle=False) as source:
        keys = {name: source[name] for name in source.files}
    by_track = defaultdict(list)
    for i, (position, mother, decision) in enumerate(zip(keys["movie"], keys["mother"], keys["frame"])):
        by_track[position, mother].append((i, decision))
    ages = np.full(len(keys["frame"]), -1, dtype=int)
    truth = np.full_like(ages, -1)
    features = {}
    with ZipFile(path) as archive:
        tracks, split = recording_split(archive)
        for track in tracks:
            decisions = by_track.pop((track.position, track.cell), [])
            if not decisions:
                continue
            video, states = load_track(archive, track)
            start, stop = observed_lifespan(states)
            events = event_frames(states, start, stop)
            for index, frame in decisions:
                if not start + FRAMES - 1 <= frame < stop - 3 or keys["split"][index] != split[track.position]:
                    raise ValueError(f"Cached decision does not match the published split or visibility: {track}, {frame}.")
                event = next_event(events, frame, 3)
                if keys["label"][index] != (event >= 0):
                    raise ValueError(f"Cached outcome does not match the annotation: {track}, {frame}.")
                ages[index] = np.searchsorted(events, frame, side="right")
                truth[index] = event
                features[index] = image_features(resize_frames(video[frame + 1 - FRAMES:frame + 1]))
    if by_track or (ages < 0).any():
        raise ValueError("Some cached windows are missing from DetecDiv.")
    return keys | {"age": ages, "event": truth, "image": np.stack([features[i] for i in range(len(ages))])}


def stage_swain(path: Path, embedding_dir: Path):
    rows, videos, _ = prepare_swain(path)
    with np.load(embedding_dir / "swain_embeddings.npz", allow_pickle=False) as source:
        import json

        saved, _ = json.loads(source["metadata"].item())
    if rows != saved:
        raise ValueError("The Swain clips differ from the cached baseline.")
    return [image_features(video) for video in videos]
