"""Exact video neighbors and local Vietoris-Rips H1 profiles."""
import json
from pathlib import Path
import numpy as np
from ripser import ripser
from sklearn.metrics import pairwise_distances
from .catalog import digest
from .neighbors import nearest


def bars(x):
    pairs = ripser(pairwise_distances(x), distance_matrix=True, maxdim=1)["dgms"][1]
    return sorted([[float(a),float(b)] for a,b in pairs if np.isfinite(b) and b>a],
                  key=lambda ab: ab[0]-ab[1])


def longest(pairs):
    return pairs[0][1]-pairs[0][0] if pairs else 0.


def profile(x, width=48, step=12):
    starts = sorted(set(range(0,len(x)-width+1,step)) | {len(x)-width})
    if starts[0] < 0:
        raise ValueError("Insufficient shots")
    rng = np.random.default_rng(42)
    baseline = [longest(bars(x[rng.choice(len(x),width,replace=False)])) for _ in range(256)]
    windows = []
    for i in starts:
        pairs = bars(x[i:i+width])
        windows.append(dict(start=i, bars=pairs, persistence=longest(pairs)))
    return dict(width=width, windows=windows, median=float(np.median(baseline)),
                p95=float(np.quantile(baseline,.95)))


if __name__ == "__main__":
    folder = Path("data/representations/md_jepa")
    film = Path("data/processed/mulholland_drive_v2.parquet")
    ctx = json.loads((folder/"contexts.json").read_text())
    if digest(film)!=ctx["metrics"]:
        raise ValueError("Metrics changed")
    rows = ctx["rows"]
    x = np.load(folder/"vectors.npy")
    assert len(x)==len(rows)
    times = np.array([sum(r["frames"])/16/ctx["fps"] for r in rows])
    # Keep extra candidates for the overlap filter.
    hits = {}
    for i, candidates in enumerate(nearest(x, k=60)):
        hits[i] = [[j,s,bool(abs(times[i]-times[j])<4)] for j,s in candidates]
    result = dict(neighbors=hits,inside=[r["inside"] for r in rows], tda=profile(x))
    tmp = film.with_suffix(".jepa.tmp")
    tmp.write_text(json.dumps(result,allow_nan=False,separators=(",",":")))
    tmp.replace(film.with_suffix(".jepa.json"))
    print("inside",sum(result["inside"]),"baseline",result["tda"]["median"],result["tda"]["p95"])
    print(sorted([(w["persistence"],w["start"]) for w in result["tda"]["windows"]],reverse=True)[:5])
