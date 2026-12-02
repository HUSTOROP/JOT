"""Report JOT AUROC and exact AUPRO on both HUST-Tac protocols."""

from collections.abc import Iterable
from contextlib import nullcontext
import csv
from itertools import chain
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

from .data import SURFACES, load_groups, load_mask, open_rgb


ROUGH_SURFACES = SURFACES[:3]
SURFACE_COUNTS = dict(zip(SURFACES, (150, 150, 156, 2364), strict=True))
METRICS = ("image_auroc", "pixel_auroc", "aupro_fpr_0_30")
COUNTS = ("test_images", "positive_images", "regions")


FPR_LIMIT = 0.30
RANK_BLOCK = 1_048_576
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def pixel_metrics(pairs: Iterable[tuple[np.ndarray, np.ndarray]], pixel_count: int) -> tuple[float, float, int]:
    scores = np.empty(pixel_count, dtype=np.float32)
    component_sizes = np.empty(pixel_count, dtype=np.uint32)
    n_regions = 0
    n_positive = 0
    offset = 0
    for prediction, mask in pairs:
        if prediction.shape != mask.shape or not np.isfinite(prediction).all():
            raise ValueError("Every prediction must be finite and aligned to its mask.")
        end = offset + mask.size
        scores[offset:end] = prediction.ravel()
        components, count = label(mask, structure=CONNECTIVITY)
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        component_sizes[offset:end] = sizes[components.ravel()]
        n_regions += count
        n_positive += int(sizes.sum())
        offset = end

    if offset != pixel_count or not n_regions or n_positive == pixel_count:
        raise ValueError("Pixel metrics require the expected number of pixels and both ground-truth classes.")

    n_negative = pixel_count - n_positive
    order = scores.argsort()[::-1]
    cutoff = FPR_LIMIT * n_negative
    seen_fp = seen_tp = last_fp = last_tp = 0
    seen_pro = last_pro = roc_area = pro_area = 0.0

    # Sort once for both metrics. Accumulate at the end of each tied score,
    # including ties that cross a block boundary.
    for start in range(0, pixel_count, RANK_BLOCK):
        end = min(start + RANK_BLOCK, pixel_count)
        indices = order[start:end]
        ranked_scores = scores[indices]
        changes = np.empty(len(indices), dtype=bool)
        changes[:-1] = ranked_scores[:-1] != ranked_scores[1:]
        changes[-1] = end == pixel_count or ranked_scores[-1] != scores[order[end]]
        thresholds = np.flatnonzero(changes)

        ranked_sizes = component_sizes[indices]
        background = ranked_sizes == 0
        fp_counts = np.cumsum(background, dtype=np.int64)
        fp = np.r_[last_fp, seen_fp + fp_counts[thresholds]]
        tp = np.r_[last_tp, seen_tp + thresholds + 1 - fp_counts[thresholds]]
        roc_area += np.trapezoid(tp, fp)

        if last_fp < cutoff:
            # Each connected component contributes one unit of overlap when
            # every pixel in it is predicted positive, regardless of its size.
            weights = np.zeros(len(indices), dtype=np.float64)
            np.divide(1.0, ranked_sizes, out=weights, where=~background)
            pro_counts = seen_pro + np.cumsum(weights)
            pro = np.r_[last_pro, pro_counts[thresholds]]
            pro_area += area_to_cutoff(fp, pro, cutoff)
            seen_pro, last_pro = pro_counts[-1], pro[-1]

        seen_fp += int(fp_counts[-1])
        seen_tp += len(indices) - int(fp_counts[-1])
        last_fp, last_tp = fp[-1], tp[-1]

    auroc = roc_area / (n_negative * n_positive)
    aupro = pro_area / (cutoff * n_regions)
    return float(auroc), float(aupro), n_regions


def area_to_cutoff(x: np.ndarray, y: np.ndarray, cutoff: float) -> float:
    right = int(np.searchsorted(x, cutoff, side="right"))
    area = np.trapezoid(y[:right], x[:right])
    if right < len(x):
        fractional_width = cutoff - x[right - 1]
        fraction = fractional_width / (x[right] - x[right - 1])
        y_cutoff = y[right - 1] + fraction * (y[right] - y[right - 1])
        area += fractional_width * (y[right - 1] + y_cutoff) / 2
    return float(area)


def evaluate_rows(surface, entries):
    labels = [mask.any() for _, _, mask in entries]
    image_auc = roc_auc_score(labels, [score for score, _, _ in entries])
    pixel_count = sum(mask.size for _, _, mask in entries)
    pixel_auc, aupro, regions = pixel_metrics(
        ((scores, mask) for _, scores, mask in entries), pixel_count,
    )
    return dict(surface=surface, test_images=len(labels), positive_images=sum(labels),
                regions=regions, image_auroc=float(image_auc),
                pixel_auroc=pixel_auc, aupro_fpr_0_30=aupro)


def evaluate(detector, root: Path, annotation_path: Path | None, scope: str, output: Path):
    surfaces = ROUGH_SURFACES if scope == "rough" else SURFACES
    if "smooth" in surfaces and annotation_path is None:
        raise ValueError("--smooth-annotations is required for all-entry evaluation.")
    archive = ZipFile(annotation_path) if annotation_path is not None else nullcontext(None)
    with archive as annotations:
        groups = load_groups(root, annotations, surfaces)
        actual = {surface: len(items) for surface, items in groups.items()}
        expected = {surface: SURFACE_COUNTS[surface] for surface in surfaces}
        if actual != expected:
            raise ValueError(f"Unexpected HUST-Tac cohort size. Expected {expected}, got {actual}.")

        predictions, entries, individual = {}, {}, {}
        for surface, samples in groups.items():
            surface_entries = []
            for sample in samples:
                if sample.content_hash not in predictions:
                    predictions[sample.content_hash] = detector.predict(open_rgb(sample.image))
                score, scores = predictions[sample.content_hash]
                surface_entries.append((score, scores, load_mask(sample, annotations)))
            entries[surface] = surface_entries
            individual[surface] = evaluate_rows(surface, surface_entries)
            print(f"Scored {surface}: {len(samples)} entries", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    scopes = ("rough", "all") if scope == "both" else (scope,)
    for name in scopes:
        included = ROUGH_SURFACES if name == "rough" else SURFACES
        rows = [individual[surface] for surface in included]
        macro = dict(surface="Macro",
                     **{field: sum(row[field] for row in rows) for field in COUNTS},
                     **{field: mean(row[field] for row in rows) for field in METRICS})
        pooled = evaluate_rows("Pooled", list(chain.from_iterable(entries[surface] for surface in included)))
        path = output / f"{name}_metrics.csv"
        pending = path.with_suffix(".part")
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, ("method", "surface", *COUNTS, *METRICS))
            writer.writeheader()
            writer.writerows(dict(method="JOT", **row) for row in [*rows, macro, pooled])
        pending.replace(path)
        print(f"Wrote {path}", flush=True)
