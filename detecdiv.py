"""Compare yeast bud-emergence forecasts on held-out DetecDiv recordings."""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import ndimage
from scipy.io import loadmat

from forecast import Clip, FRAMES, IMAGE_SIZE, MODEL_ID, SEED, embed, evaluate, resize_frames, verify_archive

DETECDIV_DOI = "10.5281/zenodo.6078462"
DETECDIV_MD5 = "66cfd66c1ac4e31112efb102df6f4f65"
FRAME_MINUTES = 5
TRACK_MEMBER = re.compile(r"(trainingdataset|testdataset)/timeseries/lstm_labeled_(.+)_(\d+)\.mat")
MORPHOLOGY_FEATURES = ("outline_area", "outline_radius", "area_change", "radius_change")


@dataclass(frozen=True)
class Track:
    member: str
    position: str
    cell: int
    published_partition: str


def recording_split(archive: ZipFile) -> tuple[list[Track], dict[str, str]]:
    tracks = []
    for name in sorted(archive.namelist()):
        if match := TRACK_MEMBER.fullmatch(name):
            partition, position, cell = match.groups()
            tracks.append(Track(name, position, int(cell), partition))
    keys = {(track.position, track.cell) for track in tracks}
    if len(tracks) != 250 or len(keys) != len(tracks):
        raise ValueError("Expected the 250 distinct annotated tracks in DetecDiv 6078462.")
    development = Counter(track.position for track in tracks if track.published_partition == "trainingdataset")
    test = Counter(track.position for track in tracks if track.published_partition == "testdataset")
    if sum(development.values()) != 200 or sum(test.values()) != 50 or development.keys() & test.keys():
        raise ValueError("The published development and test tracks must occupy disjoint positions.")
    validation = min(development, key=lambda position: (-development[position], position))
    split = dict.fromkeys(development, "train") | dict.fromkeys(test, "test")
    split[validation] = "validation"
    return tracks, split


def load_track(archive: ZipFile, track: Track) -> tuple[np.ndarray, np.ndarray]:
    with io.BytesIO(archive.read(track.member)) as raw:
        mat = loadmat(raw, variable_names=["deep", "vid"])
    states = mat["deep"].ravel()
    video = mat["vid"]
    if video.ndim != 4 or video.shape[2:] != (3, len(states)) or video.dtype != np.uint8:
        raise ValueError(f"Unexpected video shape or dtype in {track.member}: {video.shape}, {video.dtype}.")
    if not np.isin(states, (0, 1, 2, 3, 4, 5, 6)).all():
        raise ValueError(f"Unexpected budding state in {track.member}.")
    return video[:, :, 1, :].transpose(2, 0, 1), states


def observed_lifespan(states: np.ndarray) -> tuple[int, int]:
    # Keep the first continuously observable lifespan of the trapped mother cell.
    visible = np.isin(states, (1, 2, 3))
    if not visible.any():
        return 0, 0
    start = int(visible.argmax())
    missing = np.flatnonzero(~visible[start:])
    end = start + int(missing[0]) if missing.size else len(states)
    return start, end


def target_frames(states: np.ndarray, start: int, end: int, horizon: int):
    # DetecDiv marks generation boundaries when a large-budded cell returns to
    # the unbudded or small-budded state. Use labels only to build outcomes.
    lifespan = states[start:end]
    events = start + 1 + np.flatnonzero((lifespan[:-1] == 3) & np.isin(lifespan[1:], (1, 2)))
    decisions = np.arange(start + FRAMES - 1, end - horizon)
    next_event = np.append(events, -1)[np.searchsorted(events, decisions, side="right")]
    positives = (next_event >= 0) & (next_event <= decisions + horizon)
    return events, decisions, np.where(positives, next_event, -1)


def outline_size(image: np.ndarray) -> tuple[float, float]:
    smooth = ndimage.gaussian_filter(image.astype(np.float32), 0.8)
    edges = ndimage.gaussian_gradient_magnitude(smooth, 1)
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    radius = np.hypot(yy - (image.shape[0] - 1) / 2, xx - (image.shape[1] - 1) / 2)
    center = radius < 0.36 * min(image.shape)
    local_edges = edges[center]
    median = np.median(local_edges)
    threshold = median + np.median(np.abs(local_edges - median))
    outline = ndimage.binary_fill_holes(ndimage.binary_closing((edges > threshold) & center, iterations=2))
    if not outline.any():
        return 0.0, 0.0
    return float(outline.sum()), float(np.sqrt(np.mean(radius[outline] ** 2)))


def prepare(path: Path, horizon: int, clips_per_track: int, output: Path):
    rng = np.random.default_rng(SEED)
    clips, videos = [], []
    inventory: dict[str, Counter] = {}
    split_counts: dict[str, Counter] = {name: Counter() for name in ("train", "validation", "test")}
    with ZipFile(path) as archive:
        tracks, split = recording_split(archive)
        for index, track in enumerate(tracks, start=1):
            video, states = load_track(archive, track)
            start, end = observed_lifespan(states)
            events, decisions, labeled_events = target_frames(states, start, end, horizon)
            selected = np.sort(rng.choice(decisions.size, min(clips_per_track, decisions.size), replace=False))
            eligible_events = labeled_events[labeled_events >= 0]
            sampled_events = labeled_events[selected]
            sampled_positives = sampled_events[sampled_events >= 0]
            counts = dict(
                tracks=1, tracks_with_clips=int(bool(selected.size)), frames=int(states.size),
                observed_frames=end - start, annotated_events=int(events.size),
                eligible=int(decisions.size), eligible_positive=int(eligible_events.size),
                eligible_events=int(np.unique(eligible_events).size), sampled=int(selected.size),
                sampled_positive=int(sampled_positives.size), sampled_events=int(np.unique(sampled_positives).size),
            )
            inventory.setdefault(track.position, Counter()).update(counts)
            partition = split[track.position]
            split_counts[partition].update(counts)
            for decision, event in zip(decisions[selected], sampled_events):
                frame = int(decision)
                history = tuple(range(frame - FRAMES + 1, frame + 1))
                earlier_area, earlier_radius = outline_size(video[history[0]])
                area, radius = outline_size(video[frame])
                clips.append(Clip(
                    movie=track.position, split=partition, mother=track.cell, last_frame=frame, label=int(event >= 0),
                    morphology=(area, radius, area - earlier_area, radius - earlier_radius), history=history,
                    xy=(video.shape[2] // 2, video.shape[1] // 2),
                ))
                videos.append(resize_frames(video[history[0]:frame + 1]))
            if index % 50 == 0:
                print(f"Prepared {index}/{len(tracks)} tracks and {len(clips)} clips.", flush=True)

    audit = {
        "dataset": {"name": "DetecDiv", "doi": DETECDIV_DOI, "archive_md5": DETECDIV_MD5},
        "target": "Next annotated generation boundary (large-budded to unbudded or small-budded)",
        "frame_interval_minutes": FRAME_MINUTES,
        "horizon_frames": horizon,
        "input_frames": FRAMES,
        "sampling": {"method": "Uniform without replacement within each track", "clips_per_track": clips_per_track,
                     "seed": SEED},
        "positions": {position: {"split": split[position], **counts} for position, counts in inventory.items()},
        "split_coverage": split_counts,
        "reserved_external_dataset": {"lab": "Swain", "doi": "10.5281/zenodo.7018296",
                                      "file": "swain_div_1.zip"},
    }
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return clips, np.stack(videos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Original DetecDiv lifespanAnnotation.zip")
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/detecdiv"))
    parser.add_argument("--clips-per-track", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon-minutes", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true", help="Prepare and verify the dataset without model inference")
    args = parser.parse_args()
    if min(args.clips_per_track, args.batch_size, args.cpu_threads, args.horizon_minutes) < 1:
        parser.error("Clip count, batch size, CPU threads, and horizon must be positive.")
    if args.horizon_minutes % FRAME_MINUTES:
        parser.error(f"The horizon must be a multiple of the {FRAME_MINUTES}-minute frame interval.")

    verify_archive(args.archive, DETECDIV_MD5)
    args.output.mkdir(parents=True, exist_ok=True)
    clips, videos = prepare(args.archive, args.horizon_minutes // FRAME_MINUTES, args.clips_per_track, args.output)
    if args.audit_only:
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    print(f"Embedding {len(clips)} clips on {device.upper()}.", flush=True)
    features = {"morphology": np.asarray([clip.morphology for clip in clips])}
    features.update(embed(videos, args.batch_size, device))
    report = evaluate(clips, features, args.output)
    report["settings"] = {
        "dataset": DETECDIV_DOI, "checkpoint": MODEL_ID, "device": device, "seed": SEED,
        "frames": FRAMES, "image_size": IMAGE_SIZE, "horizon_minutes": args.horizon_minutes,
        "morphology_features": MORPHOLOGY_FEATURES,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["average_precision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
