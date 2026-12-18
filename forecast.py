"""Compare frozen VideoMAE probes on held-out Cell-ACDC yeast movies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

ARCHIVE_NAME = "test_data_budding_yeast.zip"
ZENODO_URLS = (
    f"https://zenodo.org/api/records/6795124/files/{ARCHIVE_NAME}/content",
    f"https://zenodo.org/records/6795124/files/{ARCHIVE_NAME}?download=1",
)
ARCHIVE_MD5 = "4380de0dd7f0c9e5f5cac1689a7787e0"
MODEL_ID = "MCG-NJU/videomae-base"
FRAMES = 8
IMAGE_SIZE = 112
CROP_SIZE = 88
SEED = 41


@dataclass(frozen=True)
class Movie:
    annotation: str
    group: str
    position: str

    @property
    def name(self) -> str:
        return f"{self.group}/{self.position}"

    def member(self, suffix: str) -> str:
        return self.annotation.removesuffix("_acdc_output.csv") + suffix


@dataclass(frozen=True)
class Cell:
    area: float
    bud: int
    division: int
    xy: tuple[int, int]
    attached_bud: bool


@dataclass(frozen=True)
class Clip:
    movie: str
    split: str
    mother: int
    last_frame: int
    label: int
    morphology: tuple[float, float, float, float]
    history: tuple[int, ...]
    xy: tuple[int, int]


def csv_rows(archive: ZipFile, member: str) -> list[dict[str, str]]:
    with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def find_movies(archive: ZipFile) -> list[Movie]:
    movies = []
    for member in sorted(archive.namelist()):
        parts = PurePosixPath(member).parts
        if len(parts) == 6 and parts[1] == "TimeLapse_2D" and member.endswith("_acdc_output.csv"):
            movies.append(Movie(member, parts[2], parts[3]))
    return movies


def assign_splits(movies: list[Movie]) -> dict[str, str]:
    groups: dict[str, list[Movie]] = {}
    for movie in movies:
        groups.setdefault(movie.group, []).append(movie)
    if len(groups) != 2:
        raise ValueError("The Cell-ACDC pilot expects two labeled recording groups.")
    development, test = sorted(groups.values(), key=len, reverse=True)
    validation = development[-1]
    split = {movie.name: "train" for movie in development[:-1]}
    split[validation.name] = "validation"
    split.update({movie.name: "test" for movie in test})
    return split


def parse_annotations(archive: ZipFile, movie: Movie):
    metadata = {item["Description"]: item["values"] for item in csv_rows(archive, movie.member("_metadata.csv"))}
    interval = float(metadata["TimeIncrement"])
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"Bad frame interval for {movie.name}: {interval}")
    tracks: dict[int, dict[int, Cell]] = {}
    for row in csv_rows(archive, movie.annotation):
        if row["is_cell_excluded"] != "0" or row["is_cell_dead"] != "0":
            continue
        frame = int(row["frame_i"])
        mother = int(row["Cell_ID"])
        relationship = row["relationship"]
        if relationship not in {"mother", "bud"}:
            continue
        # Pandas exports integer columns with missing values as decimal strings.
        relative_id = int(float(row["relative_ID"]))
        division = int(float(row["division_frame_i"])) if relationship == "mother" else -1
        area = float(row["cell_area_pxl"])
        center = (round(float(row["x_centroid"])), round(float(row["y_centroid"])))
        tracks.setdefault(mother, {})[frame] = Cell(
            area=area,
            bud=relative_id if relationship == "mother" else -1,
            division=division,
            xy=center,
            attached_bud=relationship == "bud",
        )
    return interval, tracks


def list_clips(movie: Movie, split: str, interval: float, tracks, horizon_minutes: float) -> list[Clip]:
    horizon = math.floor(horizon_minutes * 60 / interval + 0.5)
    if horizon < 1:
        raise ValueError(f"Forecast horizon is shorter than a frame in {movie.name}.")

    def bud_area(cell: Cell, frame: int) -> float:
        bud = tracks.get(cell.bud, {}).get(frame)
        return bud.area if bud is not None else 0.0

    candidates = []
    for mother, track in sorted(tracks.items()):
        divisions = sorted({cell.division for cell in track.values() if cell.division in track})
        for frame in sorted(track):
            if track[frame].attached_bud:
                continue
            history = tuple(range(frame - FRAMES + 1, frame + 1))
            if any(observation not in track for observation in range(history[0], frame + horizon + 1)):
                continue
            current, earlier = track[frame], track[history[0]]
            bud_now = bud_area(current, frame)
            candidates.append(Clip(
                movie=movie.name,
                split=split,
                mother=mother,
                last_frame=frame,
                label=int(any(frame < division <= frame + horizon for division in divisions)),
                morphology=(current.area, bud_now, current.area - earlier.area, bud_now - bud_area(earlier, history[0])),
                history=history,
                xy=current.xy,
            ))
    return candidates


def crop_frames(video, clip: Clip):
    import numpy as np

    frames = video[list(clip.history)]
    height, width = frames.shape[1:]
    x, y = clip.xy
    radius = CROP_SIZE // 2
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Cell center {clip.xy} lies outside {clip.movie} image {(width, height)}.")
    padded = np.pad(
        frames[:, max(0, y - radius):y + radius, max(0, x - radius):x + radius],
        ((0, 0), (max(0, radius - y), max(0, y + radius - height)),
         (max(0, radius - x), max(0, x + radius - width))),
        mode="edge",
    )
    return resize_frames(padded)


def resize_frames(frames, image_size=IMAGE_SIZE):
    import numpy as np
    from PIL import Image

    low, high = np.percentile(frames, (1, 99), axis=(1, 2), keepdims=True)
    scaled = np.clip((frames - low) / np.maximum(high - low, 1) * 255, 0, 255).astype(np.uint8)
    return np.stack([np.asarray(Image.fromarray(frame).resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )) for frame in scaled])


def verify_archive(path: Path, expected_md5: str = ARCHIVE_MD5) -> None:
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "md5").hexdigest()
    if checksum != expected_md5:
        raise ValueError(f"Archive does not match the published Zenodo checksum: {path}")


def download_archive(path: Path) -> None:
    if path.exists():
        verify_archive(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in ZENODO_URLS:
        try:
            print(f"Downloading Cell-ACDC from {url}", flush=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temporary = Path(target.name)
                try:
                    with urlopen(url, timeout=90) as source:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    target.flush()
                    verify_archive(temporary)
                    temporary.replace(path)
                    return
                finally:
                    temporary.unlink(missing_ok=True)
        except (OSError, URLError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Could not fetch {ARCHIVE_NAME}. Stage the ZIP and pass --archive. {errors}")


def prepare(path: Path, per_movie: int, horizon_minutes: float, include_video: bool):
    import numpy as np

    rng = np.random.default_rng(SEED)
    clips, videos = [], []
    inventory = {}
    with ZipFile(path) as archive:
        movies = find_movies(archive)
        split = assign_splits(movies)
        for movie in movies:
            interval, tracks = parse_annotations(archive, movie)
            candidates = list_clips(movie, split[movie.name], interval, tracks, horizon_minutes)
            selected = sorted(rng.choice(len(candidates), min(per_movie, len(candidates)), replace=False))
            sampled = [candidates[index] for index in selected]
            clips.extend(sampled)
            inventory[movie.name] = {
                "split": split[movie.name],
                "seconds_per_frame": interval,
                "eligible": len(candidates),
                "eligible_positive": sum(item.label for item in candidates),
                "sampled": len(sampled),
                "sampled_positive": sum(item.label for item in sampled),
            }
            print(f"{movie.name} {inventory[movie.name]}", flush=True)
            if include_video and sampled:
                with archive.open(movie.member("_phase_contr_aligned.npz")) as member:
                    with np.load(io.BytesIO(member.read()), allow_pickle=False) as array_file:
                        video = array_file["arr_0"]
                if video.ndim != 3:
                    raise ValueError(f"Expected a time × height × width array for {movie.name}.")
                videos.extend(crop_frames(video, clip) for clip in sampled)
    return clips, np.stack(videos) if videos else None, inventory


def video_pixels(batch, device: str):
    import torch

    pixels = torch.from_numpy(batch).to(device).unsqueeze(2).expand(-1, -1, 3, -1, -1)
    return pixels.float().div(127.5).sub(1.0)


def embed(videos, batch_size: int, device: str, *, model=None, variants=("ordered", "shuffled", "last_frame")):
    import numpy as np
    import torch

    if model is None:
        from transformers import VideoMAEModel

        # VideoMAE creates sinusoidal positions for the chosen clip and patch grid.
        model = VideoMAEModel.from_pretrained(MODEL_ID, num_frames=FRAMES, image_size=IMAGE_SIZE)
    model.eval().to(device)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()} ({torch.cuda.device_count()} detected, using one)", flush=True)
    result = {variant: [] for variant in variants}
    if "shuffled" in variants:
        permutations = np.array([
            np.r_[np.random.default_rng(SEED + index).permutation(FRAMES - 1), FRAMES - 1]
            for index in range(len(videos))
        ])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for variant in variants:
            start_time = time.monotonic()
            last_update = start_time
            for start in range(0, len(videos), batch_size):
                batch = videos[start:start + batch_size]
                if variant == "shuffled":
                    batch = batch[np.arange(len(batch))[:, None], permutations[start:start + len(batch)]]
                elif variant == "last_frame":
                    batch = np.repeat(batch[:, -1:], FRAMES, axis=1)
                pixels = video_pixels(batch, device)
                features = model(pixel_values=pixels).last_hidden_state.float().mean(dim=1)
                result[variant].append(features.cpu().numpy())
                now = time.monotonic()
                completed = start + len(batch)
                if completed < len(videos) and now - last_update >= 60:
                    print(f"{variant}: embedded {completed}/{len(videos)} clips", flush=True)
                    last_update = now
            print(f"{variant}: embedded {len(videos)} clips in {time.monotonic()-start_time:.1f}s", flush=True)
    return {key: np.concatenate(items) for key, items in result.items()}


def evaluate(clips: list[Clip], features: dict, output: Path) -> dict:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    split = np.array([clip.split for clip in clips])
    target = np.array([clip.label for clip in clips])
    train, validation, test = (split == key for key in ("train", "validation", "test"))
    if any(len(np.unique(target[rows])) != 2 for rows in (train, validation, test)):
        raise ValueError("Each split needs both classes. Increase --clips-per-movie and inspect division coverage.")
    movies = np.array([clip.movie for clip in clips])
    predictions = {}
    summary = {}
    for name, matrix in features.items():
        classifier = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED
        ))
        classifier.fit(matrix[train], target[train])
        score = classifier.predict_proba(matrix)[:, 1]
        column = "last_frame_score" if name == "last_frame" else name
        predictions[column] = score
        summary[name] = {
            "validation_ap": average_precision_score(target[validation], score[validation]),
            "test_ap": average_precision_score(target[test], score[test]),
            "test_ap_by_movie": {},
        }
        for movie in sorted(set(movies[test])):
            rows = test & (movies == movie)
            if len(np.unique(target[rows])) == 2:
                summary[name]["test_ap_by_movie"][movie] = average_precision_score(target[rows], score[rows])
    with (output / "predictions.csv").open("w", newline="") as stream:
        csv_out = csv.writer(stream)
        csv_out.writerow(["split", "movie", "mother", "last_frame", "label", *predictions])
        for index, clip in enumerate(clips):
            if not train[index]:
                csv_out.writerow([clip.split, clip.movie, clip.mother, clip.last_frame, clip.label,
                                  *(items[index] for items in predictions.values())])
    return {
        "splits": {key: {"clips": int(sum(rows)), "positive": int(sum(target[rows])),
                         "positive_fraction": float(target[rows].mean())}
                   for key, rows in zip(("train", "validation", "test"), (train, validation, test))},
        "average_precision": summary,
    }


def main() -> None:
    on_kaggle = Path("/kaggle/working").is_dir()
    work = Path("/kaggle/working") if on_kaggle else Path("yeast-video-results")
    archive = Path(tempfile.gettempdir()) / ARCHIVE_NAME
    if on_kaggle:
        archive = next(iter(sorted(Path("/kaggle/input").rglob(ARCHIVE_NAME))), archive)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=archive)
    parser.add_argument("--output", type=Path, default=work)
    parser.add_argument("--clips-per-movie", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--horizon-minutes", type=float, default=15)
    parser.add_argument("--morphology-only", action="store_true", help="Skip the GPU and model download.")
    args = parser.parse_args()
    if min(args.clips_per_movie, args.batch_size) < 1 or not 0 < args.horizon_minutes < 60:
        parser.error("Clip count and batch size must be positive. Horizon must be between 0 and 60 minutes.")
    if on_kaggle and not args.morphology_only:
        if importlib.util.find_spec("transformers") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "transformers==4.57.6"], check=True)
    import numpy as np

    if not args.morphology_only:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if on_kaggle and device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        device = "cpu"

    print(f"Running the forecast on {device.upper()}.", flush=True)
    download_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    clips, videos, inventory = prepare(
        args.archive, args.clips_per_movie, args.horizon_minutes, not args.morphology_only
    )
    features = {"morphology": np.array([clip.morphology for clip in clips])}
    if videos is not None:
        features.update(embed(videos, args.batch_size, device))
    report = evaluate(clips, features, args.output)
    report.update({
        "settings": {"horizon_minutes": args.horizon_minutes, "frames": FRAMES,
                     "image_size": IMAGE_SIZE, "clips_per_movie": args.clips_per_movie,
                     "seed": SEED, "checkpoint": MODEL_ID if videos is not None else None, "device": device},
        "movies": inventory,
    })
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["average_precision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
