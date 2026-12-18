"""Build the Day 10 replay from Swain microscopy and held-out predictions."""

from __future__ import annotations

import argparse
from base64 import b64encode
import csv
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from audit import event_frames, next_event
from audit_transfer import SWAIN_FRAME_MINUTES, SWAIN_HORIZON, swain_tracks, verify_swain_archive
from detecdiv import load_track, observed_lifespan
from forecast import resize_frames
from swain_transfer import HISTORY

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "swain-shape-hazard"
VIEW = "raw_pos002_2"
EXAMPLES = ((38, 54), (14, 178))


def saved_rows(predictions, cells):
    windows = {cell: {} for cell in cells}
    with predictions.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = int(row["mother"])
            if row["movie"] != VIEW or cell not in windows:
                continue
            frame = int(row["last_frame"])
            if frame in windows[cell]:
                raise ValueError(f"Duplicate forecast for cell {cell}, frame {frame}.")
            windows[cell][frame] = row
    return windows


def encode_images(frames):
    images = []
    for frame in resize_frames(frames, 192):
        with io.BytesIO() as buffer:
            Image.fromarray(frame).save(buffer, format="PNG", optimize=True)
            images.append(b64encode(buffer.getvalue()).decode("ascii"))
    return images


def make_example(archive, track, division, windows, cutoff):
    video, states = load_track(archive, track)
    start, stop = observed_lifespan(states)
    events = event_frames(states, start, stop)
    first, last = division - 10, division + 4
    if division not in events or first < start + HISTORY or last >= stop - SWAIN_HORIZON:
        raise ValueError(f"Cell {track.cell} has no eligible replay at frame {division}.")
    scores, warnings = [], []
    for frame in range(first, last + 1):
        row = windows[frame]
        event = next_event(events, frame, SWAIN_HORIZON)
        score = float(row["shape_fusion"])
        margin = float(row["shape_fusion_labeled_reference"])
        if (int(row["event"]) != event or int(row["label"]) != int(event >= 0)
                or not 0 <= score <= 1 or not math.isclose(score - cutoff, margin, abs_tol=1e-12)):
            raise ValueError(f"Forecast or annotation mismatch for cell {track.cell}, frame {frame}.")
        scores.append(score)
        if event == division and margin >= 0:
            warnings.append((division - frame) * SWAIN_FRAME_MINUTES)
    return {
        "cell": track.cell,
        "first": first,
        "division": division,
        "scores": scores,
        "images": encode_images(video[first:last + 1]),
        "warning": max(warnings, default=None),
    }


def build(archive_path, output):
    verify_swain_archive(archive_path)
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    cutoff = metrics["folds"][VIEW]["shape_fusion"]["cutoffs"]["labeled_reference"]
    windows = saved_rows(RESULTS / "predictions.csv", {cell for cell, _ in EXAMPLES})
    with ZipFile(archive_path) as archive:
        tracks = {track.cell: track for track in swain_tracks(archive) if track.position == VIEW}
        examples = [make_example(archive, tracks[cell], event, windows[cell], cutoff)
                    for cell, event in EXAMPLES]
    if examples[0]["warning"] is None or examples[1]["warning"] is not None:
        raise ValueError("The replay requires one successful warning and one missed division.")
    data = {
        "view": VIEW,
        "cutoff": cutoff,
        "frameMinutes": SWAIN_FRAME_MINUTES,
        "examples": examples,
    }
    template = (HERE / "demo_template.html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__REPLAY_DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"Built {output} with {sum(len(example['images']) for example in examples)} annotated frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent / "tmp/detecdiv/swain_timeseries.zip")
    parser.add_argument("--output", type=Path, default=HERE / "results/final-day/demo.html")
    args = parser.parse_args()
    build(args.archive, args.output)


if __name__ == "__main__":
    main()
