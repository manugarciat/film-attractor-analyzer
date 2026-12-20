"""Matched H1 experiments across films and representations."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from ripser import ripser
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from .explore import geometry, write


def experiment(x, anchors, lag, repeats=24):
    blocks = [x[anchors + i*lag] for i in range(3 if lag else 1)]
    vectors = np.concatenate(blocks, axis=1) / np.sqrt(len(blocks))
    geo = geometry(vectors, limit=8)
    bars = geo.pop("bars")
    peak = bars[0][1]-bars[0][0] if bars else 0.
    control = []
    if lag:
        rng = np.random.default_rng(421)
        squares = [pairwise_distances(b)**2 for b in blocks]
        for _ in range(repeats):
            total = squares[0].copy()
            for d in squares[1:]:
                idx = rng.permutation(len(d))
                total += d[np.ix_(idx, idx)]
            dist = np.sqrt(total/3)
            np.fill_diagonal(dist, 0)
            diagram = ripser(dist, distance_matrix=True, maxdim=1)["dgms"][1]
            control.append(float(np.max(diagram[:,1]-diagram[:,0], initial=0)))
    return dict(geometry=geo, bars=bars, peak=peak, control=control,
                lag=lag, dimensions=vectors.shape[1])


def publish(root):
    out = root/"processed"
    rep = root/"representations"
    atlas = json.loads((out/"atlas.json").read_text())
    films = {}
    for name in atlas["films"]:
        md = name=="mulholland_drive"
        folder = rep/"md_clip_h" if md else rep/name.removesuffix("_analysis")/"clip"
        clip = pl.read_parquet(folder/"embeddings.parquet").sort("shot_number")
        stem = name+"_v2"
        shots = pl.read_parquet(out/(stem+".parquet")).sort("shot_number")
        if not clip["shot_number"].equals(shots["shot_number"]) or set(clip["model_sha256"])!={atlas["model"]}:
            raise ValueError(name)
        if len(shots)<264:
            continue
        anchors = np.linspace(0,len(shots)-9,256).round().astype(int)
        vectors = dict(clip=clip["embedding"].to_numpy())
        if md:
            for key in ("image","audio","joint","sequence","subtitles"):
                vectors[key] = np.load(rep/"md_gemma2"/(key+".npy"))
            vectors["jepa"] = np.load(rep/"md_jepa/vectors.npy")
        results = {}
        for key, x in vectors.items():
            if len(x)!=len(shots) or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
                raise ValueError(key)
            for lag in (0,1,4):
                results[f"{key}-{lag}"] = experiment(x, anchors, lag)
        films[stem] = dict(ids=shots["shot_number"].to_list(), anchors=anchors.tolist(), results=results)
        print(stem, [(k,round(r["peak"],4)) for k,r in results.items()],flush=True)
    write(out/"experiments.json", films)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        publish(Path("data"))
