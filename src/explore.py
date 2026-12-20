"""Publish normalized-time matrix summaries and explicit representatives of local H1."""
import hashlib
import json
from .neighbors import publish_matrix
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl
from ripser import ripser
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits


def representative(dist, cocycle, scale):
    """Find a shortest edge-count closed walk with nonzero Z/2 pairing."""
    marked = {tuple(sorted((int(i), int(j)))) for i,j,c in cocycle if c%2 and dist[i,j]<=scale}
    links = [[] for _ in dist]
    for i,j in zip(*np.where(np.triu(dist<=scale,1))):
        bit = int((i,j) in marked)
        links[i].append((j,bit))
        links[j].append((i,bit))
    best = []
    for root in sorted({a for a,_ in marked}):
        queue = deque([(root,0)])
        prev = {(root,0):None}
        while queue:
            node,parity = queue.popleft()
            if node == root and parity:
                path = []
                state = (node,parity)
                while prev[state] is not None:
                    path.append(int(state[0]))
                    state = prev[state]
                if not best or len(path)<len(best):
                    best = path
                break
            for j,bit in links[node]:
                state = (j,parity^bit)
                if state not in prev:
                    prev[state] = (node,parity)
                    queue.append(state)
    if not best:
        raise ValueError("No dual cycle at this scale")
    return best


def geometry(x, expected=None, limit=None):
    dist = pairwise_distances(x)
    np.fill_diagonal(dist,0)
    result = ripser(dist,distance_matrix=True,maxdim=1,do_cocycles=True)
    pairs = result["dgms"][1]
    order = sorted(range(len(pairs)),key=lambda i:float(pairs[i,0])-float(pairs[i,1]))
    if expected is not None and (len(order)!=len(expected) or (order and not np.allclose(pairs[order],expected))):
        raise ValueError("Stale H1 profile")
    if limit:
        order = order[:limit]
    cycles = [representative(dist,result["cocycles"][1][i],float(pairs[i].mean())) for i in order]
    centered = x.astype(float)-x.mean(0,dtype=float)
    values,basis = np.linalg.eigh(centered@centered.T)
    xyz = basis[:,::-1][:,:3]*np.sqrt(np.maximum(0,values[::-1][:3]))
    return dict(bars=pairs[order].tolist(), count=len(pairs), xyz=xyz.round(6).tolist(), cycles=cycles,
                variance=float(values[-3:].sum()/max(values.sum(),1e-12)))


def summary(vectors, starts, ends, n=128):
    edges = np.linspace(0,ends[-1],n+1)
    weights = np.maximum(0,np.minimum(ends,edges[1:,None])-np.maximum(starts,edges[:-1,None]))
    if not np.allclose(weights.sum(1),np.diff(edges),atol=1e-4):
        raise ValueError("Expected continuous shots")
    if len(vectors)!=len(starts) or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError("Expected one unit vector per shot")
    means = (weights/np.diff(edges)[:,None]) @ vectors
    return (means@means.T).round(5).ravel().tolist()


def write(file,payload):
    tmp=file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")))
    tmp.replace(file)


def scales(x):
    profiles = []
    for width in (24, 96, len(x)):
        step = width//4
        windows = []
        for start in sorted({*range(0,len(x)-width+1,step),len(x)-width}):
            geo = geometry(x[start:start+width], limit=12)
            bars = geo.pop("bars")
            peak = bars[0][1]-bars[0][0] if bars else 0
            windows.append(dict(start=start, bars=bars, persistence=peak, geometry=geo))
        profiles.append(dict(width=width, step=step, windows=windows))
    return profiles


def publish(root):
    out = root/"processed"
    rep = root/"representations"
    atlas = json.loads((out/"atlas.json").read_text())
    films = {}
    for name in atlas["films"]:
        md = name=="mulholland_drive"
        stem = name+"_v2"
        df = pl.read_parquet(out/(stem+".parquet")).sort("shot_number")
        folder = rep/"md_clip_h" if md else rep/name.removesuffix("_analysis")/"clip"
        clip = pl.read_parquet(folder/"embeddings.parquet").sort("shot_number")
        if not clip["shot_number"].equals(df["shot_number"]) or set(clip["model_sha256"])!={atlas["model"]}:
            raise ValueError(name)
        starts,ends = [df[k].to_numpy() for k in ("start_time","end_time")]
        vectors = dict(clip=clip["embedding"].to_numpy())
        if md:
            for k in ("image","audio","joint","sequence","subtitles"):
                vectors[k]=np.load(rep/"md_gemma2"/(k+".npy"))
            vectors["jepa"]=np.load(rep/"md_jepa/vectors.npy")
            for key, matrix in vectors.items():
                if key == "clip":
                    continue
                if len(matrix)!=len(df) or not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4):
                    raise ValueError(key)
                model = "V-JEPA 2" if key=="jepa" else "Gemma / "+key
                publish_matrix(out/f"{stem}.{key}.similarity.bin",df["shot_number"].to_list(),matrix,
                               dict(model=model,sha256=hashlib.sha256(matrix.tobytes()).hexdigest()))
            write(out/(stem+".scales.json"),scales(vectors["jepa"]))
            tda=json.loads((out/(stem+".jepa.json")).read_text())["tda"]
            windows={w["start"]:geometry(vectors["jepa"][w["start"]:w["start"]+tda["width"]],w["bars"])
                     for w in tda["windows"]}
            write(out/(stem+".cycles.json"),windows)
        films[stem] = dict(duration=float(ends[-1]), matrices={
            k:summary(x,starts,ends) for k,x in vectors.items()})
    write(out/"comparisons.json",dict(size=128,films=films))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        publish(Path("data"))
