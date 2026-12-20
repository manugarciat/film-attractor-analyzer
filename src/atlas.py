"""Compare shots in a shared CLIP space. Run from the analyzer root."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .catalog import digest


def cluster(x, films, k):
    counts = np.bincount(films)
    weights = len(x) / (len(counts) * counts[films])
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(x, sample_weight=weights)
    distances = np.linalg.norm(x - model.cluster_centers_[labels], axis=1)
    return labels, distances


def compare(x, films, k):
    norms = np.linalg.norm(x, axis=1)
    if not np.allclose(norms, 1, atol=1e-3):
        raise ValueError("Expected normalized embeddings")
    x = x / norms[:, None]
    labels, distances = cluster(x, films, k)
    counts = np.bincount(films)
    hits = [[] for _ in x]
    for film in range(len(counts)):
        dest = np.flatnonzero(films == film)
        other = np.flatnonzero(films != film)
        target = x[dest].T
        for start in range(0, len(other), 256):
            ids = other[start:start+256]
            scores = x[ids] @ target
            best = np.argsort(-scores, axis=1, kind="stable")[:, :3]
            for i, row, choices in zip(ids, scores, best, strict=True):
                hits[i].extend([int(dest[j]), round(float(row[j].clip(-1, 1)), 5)]
                               for j in choices)
    return labels, distances, hits


def build(root, sources, k=18):
    if len(sources) < 2:
        raise ValueError("Need at least two films")
    models, rows, matrices = set(), [], []
    out = root / "processed"
    for i, (name, folder) in enumerate(sources.items()):
        shots = pl.read_parquet(out / (name + "_v2.parquet"))
        vectors = pl.read_parquet(root / "representations" / folder / "embeddings.parquet")
        models.update(vectors["model_sha256"].to_list())
        if len(models) != 1 or None in models:
            raise ValueError("Incompatible model hashes")
        joined = shots.join(vectors, on="shot_number", validate="1:1").sort("shot_number")
        if not joined.height or joined.height != shots.height or joined.height != vectors.height:
            raise ValueError("Misaligned shot IDs")
        matrices.append(joined["embedding"].to_numpy())
        for n, t, path, sha in joined.select("shot_number", "start_time", "keyframe_path",
                                             "keyframe_sha256").iter_rows():
            jpg = Path(path).resolve()
            local = jpg.relative_to(out.resolve()).as_posix()
            if digest(jpg) != sha:
                raise ValueError(f"Changed image {local}")
            rows.append(dict(film=i, shot=n, time=round(t, 3), path=local))
    labels, distances, hits = compare(np.vstack(matrices), np.array([r["film"] for r in rows]), k)
    # Remove the mean of each film before clustering, retaining original cosines.
    centered = np.vstack([m - m.mean(axis=0) for m in matrices])
    relative, residual = cluster(centered, np.array([r["film"] for r in rows]), k)
    for i, row in enumerate(rows):
        row.update(relative=int(relative[i])+1, residual=round(float(residual[i]), 5))
        row.update(group=int(labels[i])+1, distance=round(float(distances[i]), 5), hits=hits[i])
    payload = dict(films=list(sources), model=models.pop(), k=k, rows=rows)
    temp = out / "atlas.json.tmp"
    temp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf8")
    temp.replace(out / "atlas.json")
    print(len(rows), "shots", np.bincount(labels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("films", nargs="+", help="metrics stem without _v2=representation folder")
    cli.add_argument("--k", type=int, default=18)
    args = cli.parse_args()
    sources = dict(arg.split("=", 1) for arg in args.films)
    if len(sources) != len(args.films):
        cli.error("Duplicate film")
    with threadpool_limits(limits=4):
        build(Path("data"), sources, args.k)
