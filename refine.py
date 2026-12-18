"""Select and verify a regularized yeast forecast with smaller subgroup errors."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from audit import cell_bootstrap, cutoff, interval, measure, subgroup
from audit_transfer import fit_head
from forecast import SEED
from refine_features import stage_local, stage_swain

AGE_BOUNDARY = 16
FEATURES = ("video", "video_pca", "image", "hybrid", "hybrid_pca")
STRENGTHS = (0.0003, 0.003, 0.03, 0.3)
AGE_PENALTIES = (0.0, 10.0, 100.0)
PCA_COMPONENTS = 32
AUDIT = Path("yeast_video/results/forecast-audit")


@dataclass(frozen=True)
class Candidate:
    features: str
    c: float
    age_penalty: float


def prepared_features(video, image, train, family):
    if family == "image":
        raw = image
    elif family.startswith("hybrid"):
        raw = np.column_stack((video, image))
    else:
        raw = video
    scale = StandardScaler().fit(raw[train])
    scaled = scale.transform(raw)
    projection = np.eye(raw.shape[1])
    if family.endswith("pca"):
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
        basis = pca.fit(scaled[train, :video.shape[1]]).components_.T
        if family == "hybrid_pca":
            projection = np.zeros((raw.shape[1], PCA_COMPONENTS + image.shape[1]))
            projection[:video.shape[1], :PCA_COMPONENTS] = basis
            projection[video.shape[1]:, PCA_COMPONENTS:] = np.eye(image.shape[1])
        else:
            projection = basis
    if family.startswith("hybrid"):
        # Share regularization between the feature sets despite their different sizes.
        projection[:video.shape[1]] *= min(1, np.sqrt(image.shape[1] / (projection.shape[1] - image.shape[1])))
    return scale, projection, scaled @ projection


def age_directions(x, label, older, position, train):
    """Find score shifts associated with age among negatives in the same view."""
    differences = []
    for view in np.unique(position[train]):
        negative = train & (position == view) & ~label
        if (negative & older).sum() < 3 or (negative & ~older).sum() < 3:
            continue
        difference = x[negative & older].mean(axis=0) - x[negative & ~older].mean(axis=0)
        norm = np.linalg.norm(difference)
        if norm > 0:
            differences.append(difference / norm)
    if not differences:
        return np.empty((0, x.shape[1])), np.empty(0)
    _, values, directions = np.linalg.svd(np.stack(differences), full_matrices=False)
    return directions, values


def shrink_direction(x, directions, changes):
    return x + ((x @ directions.T) * changes) @ directions


def fit_candidate(x, label, train, directions, singular, candidate):
    changes = 1 / np.sqrt(1 + candidate.age_penalty * singular**2) - 1
    if candidate.age_penalty:
        fit_x = shrink_direction(x[train], directions, changes)
    else:
        fit_x = x[train]
    logit = LogisticRegression(C=candidate.c, class_weight="balanced", max_iter=1000, random_state=SEED)
    logit.fit(fit_x, label[train])
    coef = logit.coef_[0]
    if candidate.age_penalty:
        coef = shrink_direction(coef, directions, changes)
    return coef, float(logit.intercept_[0])


def diagnostic(label, scores, older):
    alerts = scores >= cutoff(label, scores)
    negative = ~label
    earlier, later = negative & ~older, negative & older
    age_gap = float(alerts[earlier].mean() - alerts[later].mean()) if earlier.any() and later.any() else None
    return {"ap": float(average_precision_score(label, scores)),
            "recall_at_10pct_fpr": float(alerts[label].mean()), "age_fpr_gap": age_gap}


def folds(video, data):
    labels, position = data["label"].astype(bool), data["movie"]
    older, development = data["age"] >= AGE_BOUNDARY, data["split"] != "test"
    results = {}
    candidates = [Candidate(*args) for args in product(FEATURES, STRENGTHS, AGE_PENALTIES)]
    by_candidate = {candidate: [] for candidate in candidates}
    baseline = []
    for view in np.unique(position[development]):
        train = development & (position != view)
        test = development & (position == view)
        original = fit_head(video[train], labels[train])
        base_fit = original.predict_proba(video[train])[:, 1]
        base_test = original.predict_proba(video[test])[:, 1]
        baseline.append({"view": str(view), **diagnostic(labels[test], base_test, older[test]),
                         "train_ap": float(average_precision_score(labels[train], base_fit))})
        for family in FEATURES:
            _, _, x = prepared_features(video, data["image"], train, family)
            directions, singular = age_directions(x, labels, older, position, train)
            for candidate in (item for item in candidates if item.features == family):
                coef, intercept = fit_candidate(x, labels, train, directions, singular, candidate)
                scores = expit(x @ coef + intercept)
                by_candidate[candidate].append({
                    "view": str(view), **diagnostic(labels[test], scores[test], older[test]),
                    "train_ap": float(average_precision_score(labels[train], scores[train])),
                })
        print(f"Completed development fold {view}.", flush=True)
    for candidate, scores in by_candidate.items():
        results[candidate] = summarize(scores)
    return summarize(baseline), results


def summarize(scores):
    return {"folds": scores, "mean_ap": float(np.mean([row["ap"] for row in scores])),
            "mean_recall_at_10pct_fpr": float(np.mean([row["recall_at_10pct_fpr"] for row in scores])),
            "mean_absolute_age_fpr_gap": float(np.mean([abs(row["age_fpr_gap"]) for row in scores
                                                        if row["age_fpr_gap"] is not None])),
            "mean_train_ap": float(np.mean([row["train_ap"] for row in scores]))}


def select(video, data, output):
    baseline, results = folds(video, data)
    # Match the false-alarm budget within each development view. Candidates must
    # increase ranking and event-window detection while reducing the age gap.
    eligible = [candidate for candidate, result in results.items()
                if result["mean_ap"] > baseline["mean_ap"]
                and result["mean_recall_at_10pct_fpr"] >= baseline["mean_recall_at_10pct_fpr"] - 0.02
                and result["mean_absolute_age_fpr_gap"] <= baseline["mean_absolute_age_fpr_gap"] - 0.01]
    selected = max(eligible, key=lambda candidate: results[candidate]["mean_ap"]) if eligible else None
    report = {"age_boundary": AGE_BOUNDARY, "baseline": baseline,
              "selection": "Maximize mean held-out AP, with at most 2 percentage points of recall loss "
                           "and at least 1 point reduction in mean absolute age gap at the same false-alarm rate.",
              "selected": asdict(selected) if selected else None,
              "candidates": [{"model": asdict(candidate), "eligible": candidate in eligible, **result}
                             for candidate, result in results.items()]}
    (output / "development.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Selected {selected} using the six development views.", flush=True)


def paired_deltas(rows, scores, thresholds, check_age):
    labels = np.array([row["label"] for row in rows], dtype=bool)
    weights = cell_bootstrap(rows)
    original, refined = scores
    delta_ap = np.array([average_precision_score(labels, refined, sample_weight=w)
                         - average_precision_score(labels, original, sample_weight=w)
                         for w in weights if w @ labels])
    result = {"average_precision_95_interval": interval(delta_ap)}
    if check_age:
        age = np.array([row["prior_boundaries"] >= AGE_BOUNDARY for row in rows])
        earlier, later = ~labels & ~age, ~labels & age
        old_alert, new_alert = (score >= threshold for score, threshold in zip(scores, thresholds))
        old = (weights @ (earlier & old_alert)) / (weights @ earlier) - (weights @ (later & old_alert)) / (weights @ later)
        new = (weights @ (earlier & new_alert)) / (weights @ earlier) - (weights @ (later & new_alert)) / (weights @ later)
        result["absolute_age_fpr_gap_change_95_interval"] = interval(np.abs(new) - np.abs(old))
    return result


def evaluate_rows(rows, scores, thresholds, frame_minutes, check_age=False):
    labels = np.array([row["label"] for row in rows], dtype=bool)
    old, new = ["original", "refined"]
    for row, original, refined in zip(rows, *scores, strict=True):
        row.update(original=float(original), refined=float(refined))
    result = {
        name: measure(rows, name, threshold, frame_minutes)
        for name, threshold in zip((old, new), thresholds)
    }
    result["matched_false_alarm_budget"] = {
        name: measure(rows, name, cutoff(labels, score), frame_minutes)
        for name, score in zip((old, new), scores)
    }
    if check_age:
        weights = cell_bootstrap(rows)
        for name, threshold, score in zip((old, new), thresholds, scores):
            result[name]["age"] = subgroup(rows, name, threshold, "prior_boundaries", AGE_BOUNDARY, weights)
            result["matched_false_alarm_budget"][name]["age"] = subgroup(
                rows, name, cutoff(labels, score), "prior_boundaries", AGE_BOUNDARY, weights,
            )
    result["paired_change"] = paired_deltas(rows, scores, thresholds, check_age)
    return result


def local_rows(data, mask):
    return [dict(movie=str(data["movie"][i]), mother=int(data["mother"][i]), last_frame=int(data["frame"][i]),
                 event=int(data["event"][i]), label=int(data["label"][i]), prior_boundaries=int(data["age"][i]))
            for i in np.flatnonzero(mask)]


def write_windows(path, rows):
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identify(row):
    return row["movie"], int(row["mother"]), int(row["last_frame"])


def baseline_from_csv(rows, path):
    with path.open(newline="") as stream:
        original = {identify(row): row for row in csv.DictReader(stream)}
    scores = []
    for row in rows:
        saved = original[identify(row)]
        if row["label"] != int(saved["label"]) or row["event"] != int(saved["event"]):
            raise ValueError(f"Original benchmark targets differ at {identify(row)}.")
        scores.append(float(saved["shuffled"]))
    return np.array(scores)


def run_final(video, data, output, embedding_dir, swain_archive):
    choice = json.loads((output / "development.json").read_text())["selected"]
    if choice is None:
        raise ValueError("No candidate met the prespecified development criteria.")
    winner = Candidate(**choice)
    train, validation, test = [data["split"] == key for key in ("train", "validation", "test")]
    label = data["label"].astype(bool)
    scaler, projection, x = prepared_features(video, data["image"], train, winner.features)
    directions, singular = age_directions(x, label, data["age"] >= AGE_BOUNDARY, data["movie"], train)
    coef, bias = fit_candidate(x, label, train, directions, singular, winner)
    refined = expit(x @ coef + bias)
    original_cutoff = json.loads((AUDIT / "local.json").read_text())["models"]["shuffled"]["cutoff"]
    refined_cutoff = cutoff(label[validation], refined[validation])
    thresholds = original_cutoff, refined_cutoff
    # The compact checkpoint only needs image inputs at inference time.
    weights = (projection @ coef) / scaler.scale_
    intercept = bias - scaler.mean_ @ weights
    np.savez(output / "model.npz", feature_family=winner.features, coefficients=weights,
             intercept=intercept, cutoff=refined_cutoff)

    val_rows, test_rows = local_rows(data, validation), local_rows(data, test)
    val_original = baseline_from_csv(val_rows, AUDIT / "local_windows.csv")
    test_original = baseline_from_csv(test_rows, AUDIT / "local_windows.csv")
    report = {
        "model": choice, "cutoffs": {"original": original_cutoff, "refined": refined_cutoff},
        "validation": evaluate_rows(val_rows, (val_original, refined[validation]), thresholds, 5, True),
        "detecdiv_test": evaluate_rows(test_rows, (test_original, refined[test]), thresholds, 5, True),
    }
    with np.load(embedding_dir / "swain_embeddings.npz", allow_pickle=False) as cache:
        swain_video, (swain_rows, _) = cache["features"], json.loads(cache["metadata"].item())
    image_cache = embedding_dir / "refine_swain.npy"
    if not image_cache.exists():
        np.save(image_cache, stage_swain(swain_archive, embedding_dir))
    swain_image = np.load(image_cache, allow_pickle=False)
    if winner.features == "image":
        swain_raw = swain_image
    elif winner.features.startswith("hybrid"):
        swain_raw = np.column_stack((swain_video, swain_image))
    else:
        swain_raw = swain_video
    original_swain = baseline_from_csv(swain_rows, AUDIT / "swain_windows.csv")
    refined_swain = expit(swain_raw @ weights + intercept)
    report["swain_test"] = evaluate_rows(swain_rows, (original_swain, refined_swain), thresholds, 2.5)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_windows(output / "detecdiv_test.csv", test_rows)
    write_windows(output / "swain_test.csv", swain_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("select", "evaluate"))
    parser.add_argument("--embedding-directory", type=Path, default=Path("tmp/detecdiv/audit-embedding"))
    parser.add_argument("--detecdiv-archive", type=Path, default=Path("tmp/detecdiv/lifespanAnnotation.zip"))
    parser.add_argument("--swain-archive", type=Path, default=Path("tmp/detecdiv/swain_timeseries.zip"))
    parser.add_argument("--output", type=Path, default=Path("yeast_video/results/refinement"))
    args = parser.parse_args()
    directory = args.embedding_directory
    args.output.mkdir(parents=True, exist_ok=True)
    local_cache = directory / "refine_local.npz"
    if not local_cache.exists():
        np.savez(local_cache, **stage_local(args.detecdiv_archive, directory))
    with np.load(local_cache, allow_pickle=False) as cache:
        data = {key: cache[key] for key in cache.files}
    video = np.load(directory / "shuffled.npy", allow_pickle=False)
    if args.step == "select":
        select(video, data, args.output)
    else:
        run_final(video, data, args.output, directory, args.swain_archive)


if __name__ == "__main__":
    main()
