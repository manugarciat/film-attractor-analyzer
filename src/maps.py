"""Publish visual, dialogue and fused embedding maps and a time-normalized visual signature."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from src.catalog import digest
from src.neighbors import nearest


def signature(x, starts, ends, size=64):
    edges = np.linspace(0, ends[-1], size+1)
    weights = np.maximum(0, np.minimum(edges[1:, None], ends) -
                         np.maximum(edges[:-1, None], starts))
    if np.any(weights.sum(axis=1) == 0):
        raise ValueError("Empty time bin")
    means = (weights / weights.sum(axis=1, keepdims=True)) @ x
    return means @ means.T


def fuse(x, starts, ends, windows, y):
    """Average unit CLIP vectors by overlap, then combine two unit blocks equally."""
    left = np.array([w["start"] for w in windows])[:, None]
    right = np.array([w["end"] for w in windows])[:, None]
    weights = np.maximum(0, np.minimum(right, ends) - np.maximum(left, starts))
    visual = weights @ x
    norm = np.linalg.norm(visual, axis=1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Window without a visual representation")
    visual = (visual / norm).astype(np.float32)
    return visual, np.concatenate([visual, y], axis=1) * np.float32(2**-0.5)


def project(x, rows, model, k):
    if len(rows) != len(x) or not 1 < k < len(rows):
        raise ValueError("Invalid row count or k")
    pca = PCA(n_components=3, svd_solver="full")
    coords = pca.fit_transform(x)
    fit = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
    density = HDBSCAN(min_cluster_size=8, min_samples=4, copy=True).fit_predict(x)
    neighbors = list(nearest(x, 10))
    perplexity = min(30, len(x)-1)
    nonlinear = TSNE(n_components=3, perplexity=perplexity, init="pca",
                     random_state=42, learning_rate="auto").fit_transform(x)

    def recall(points):
        projected = points @ points.T
        d = np.diag(projected)
        distances = d[:, None] + d[None, :] - 2*projected
        np.fill_diagonal(distances, np.inf)
        orders = distances.argsort(axis=1)[:, :10]
        return float(np.mean([len(set(order) & {j for j, _ in hits}) / len(hits)
                              for order, hits in zip(orders, neighbors)]))

    for i, hits in enumerate(neighbors):
        rows[i].update(xyz=coords[i].tolist(), tsne=nonlinear[i].tolist(),
                       group=int(fit.labels_[i]), density=int(density[i]), hits=hits)
    for label in np.unique(fit.labels_):
        indices = np.flatnonzero(fit.labels_ == label)
        for i, hits in zip(indices, nearest(x[indices], 10)):
            rows[i]["local"] = [(int(indices[j]), score) for j, score in hits]
    return dict(model=model, rows=rows, dimensions=x.shape[1], variance=pca.explained_variance_ratio_.tolist(),
                k=k, silhouette=float(silhouette_score(x, fit.labels_)), recall=recall(coords),
                tsneRecall=recall(nonlinear), perplexity=perplexity)


def publish(film, visual, dialogue, k):
    shots = pl.read_parquet(film)
    frames = pl.read_parquet(visual / "embeddings.parquet")
    ids = shots["shot_number"].to_list()
    starts, ends = shots["start_time"].to_numpy(), shots["end_time"].to_numpy()
    if (ids != frames["shot_number"].to_list() or np.any(ends <= starts)
            or np.any(starts[1:] < ends[:-1] - 1e-6)
            or frames["keyframe_sha256"].to_list() != [digest(Path(p)) for p in shots["keyframe_path"]]):
        raise ValueError("Mismatched visual input")
    x = frames["embedding"].to_numpy()
    meta = json.loads((visual / "manifest.json").read_text())
    if frames["model_sha256"].unique().to_list() != [meta["sha256"]]:
        raise ValueError("Wrong model")
    rows = [dict(shot=i, start=a, end=b) for i, a, b in zip(ids, starts, ends)]
    image = project(x, rows, meta["model"], k)
    image["sha256"] = meta["sha256"]
    image["signature"] = signature(x, starts, ends).tolist()
    text_meta = json.loads((dialogue / "manifest.json").read_text())
    if digest(dialogue / "windows.json") != text_meta["inputs_sha256"]:
        raise ValueError("Changed subtitle windows")
    windows = json.loads((dialogue / "windows.json").read_text(encoding="utf8"))
    for row in windows:
        i = int(np.searchsorted(ends, row["anchor"], side="right"))
        if i >= len(ids) or starts[i] > row["anchor"]:
            raise ValueError("Cue outside film")
        row["shot"] = ids[i]
    y = np.load(dialogue / "vectors.npy")
    text = project(y, windows, text_meta["model"], k)
    text["sha256"] = text_meta["sha256"]
    text["source"] = json.loads((dialogue / "source.json").read_text())
    pl.DataFrame({key: [r[key] for r in windows] for key in ("start", "end", "anchor", "shot", "cues", "text")}).with_columns(
        pl.Series("embedding", y)).write_parquet(dialogue / "embeddings.parquet")
    visual_means, combined = fuse(x, starts, ends, windows, y)
    aligned = [{key: w[key] for key in ("start", "end", "anchor", "shot", "cues", "text")}
               for w in windows]
    mixed = project(combined, aligned, "CLIP + Qwen", k)
    mixed["source"] = dict(image=meta["sha256"], text=text_meta["sha256"],
                           windows=text_meta["inputs_sha256"], visual_weight=0.5)
    for i, row in enumerate(aligned):
        row["scores"] = {j: [float(visual_means[i] @ visual_means[j]), float(y[i] @ y[j])]
                         for j, _ in row["hits"] + row["local"]}
    for view in [image, text, mixed]:
        labels = np.array([r["density"] for r in view["rows"]])
        print("HDBSCAN", labels.max()+1, "unassigned", (labels < 0).sum())
        print(view["model"], sum(view["variance"]), view["recall"], view["tsneRecall"], view["silhouette"])
    dest = film.with_suffix(".maps.json")
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(dict(image=image, text=text, mixed=mixed, duration=float(ends[-1])),
                               allow_nan=False, separators=(",", ":")), encoding="utf8")
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["film", "visual", "dialogue"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--k", type=int, default=8)
    with threadpool_limits(limits=4):
        publish(**vars(parser.parse_args()))
