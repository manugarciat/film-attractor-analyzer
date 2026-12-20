"""Sequential visual features for a CFR proxy and an existing cut list."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import polars as pl

from .catalog import digest


def describe(image, gray, previous):
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)
    L, a, b = cv.split(lab)
    hue, sat, _ = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    angle = hue.astype(np.float32) * (np.pi / 90)
    weights = sat.astype(np.float32) / 255
    hist = np.bincount(L.ravel(), minlength=256).reshape(64, 4).sum(1)
    p = hist[hist > 0] / L.size
    lo, hi = np.searchsorted(hist.cumsum(), [L.size * .05, L.size * .95])
    edges = cv.Canny(gray, 50, 150)
    y, x = np.nonzero(edges)
    h, w = gray.shape
    motion = None
    if previous is not None:
        flow = cv.calcOpticalFlowFarneback(previous, gray, None, .5, 3, 15, 3, 5, 1.2, 0)
        motion = float(cv.magnitude(*cv.split(flow)).mean() * 100 / np.hypot(h, w))
    return dict(avg_L=L.mean()/2.55, avg_a=a.mean()-128, avg_b=b.mean()-128,
                avg_brightness=gray.mean(), avg_contrast=gray.std(),
                L_p05_bin=lo*4/2.55, L_p95_bin=hi*4/2.55,
                entropy_L_bits=float(-p @ np.log2(p)),
                chroma_lab=cv.magnitude(a.astype('f')-128, b.astype('f')-128).mean().item(),
                avg_darkness=(gray < 30).mean(), avg_saturation=sat.mean(),
                hue_x=(weights*np.cos(angle)).mean().item(),
                hue_y=(weights*np.sin(angle)).mean().item(),
                edge_density=x.size/gray.size,
                edge_x=float((x.mean()+.5)/w) if x.size else None,
                edge_y=float((y.mean()+.5)/h) if y.size else None,
                avg_motion=motion)


def extract(video, cuts, hz=2, width=160, keyframes=None):
    cap = cv.VideoCapture(str(video))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < hz <= fps or width < 2:
            raise ValueError("Invalid proxy or sampling parameters")
        height = max(2, round(width * cap.get(4)/cap.get(3)))
        start = np.rint(cuts['start_time'].to_numpy()*fps).astype(int)
        end = np.rint(cuts['end_time'].to_numpy()*fps).astype(int)
        if (not len(start) or start[0] != 0 or np.any(end <= start)
                or not np.array_equal(start[1:], end[:-1])
                or cuts['shot_number'].to_list() != list(range(len(start)))):
            raise ValueError("Expected contiguous, zero-based shots")
        grid = set(np.rint(np.arange(0, end[-1], fps/hz)).astype(int))
        grid.discard(end[-1])
        # Supplement short shots only when the grid misses all valid motion pairs.
        targets = set(grid)
        for a, b in zip(start, end):
            if not any(i in grid for i in range(a+1, b)):
                targets.add(int(b-1))
        if keyframes is not None:
            keyframes.mkdir(parents=True, exist_ok=True)
        middle = (start+end)//2
        rows = []
        prev = None
        shot = 0
        for i in range(end[-1]):
            if not cap.grab():
                raise IOError(f"Missing frame {i}")
            if i == end[shot]:
                shot += 1
            save = keyframes is not None and i == middle[shot]
            if not save and i not in targets and i+1 not in targets:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise IOError(f"Decode failure at {i}")
            if save:
                path = keyframes / f"shot_{shot:04d}_frame_{i}.jpg"
                if not cv.imwrite(str(path), frame):
                    raise IOError(f"Cannot save {path}")
            small = cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
            if i in targets:
                features = describe(small, gray, prev if i > start[shot] else None)
                rows.append(dict(frame=i, time_us=round(i*1e6/fps), shot_number=shot,
                                 on_grid=i in grid, **features))
            prev = gray
        if cap.grab():
            raise ValueError("Cut list ends before video")
        return pl.DataFrame(rows, infer_schema_length=None).with_columns(
            method=pl.lit("visual-v2"), fps=pl.lit(fps), width=pl.lit(width),
            hz=pl.lit(hz), video_sha256=pl.lit(digest(video)))
    finally:
        cap.release()


def aggregate(samples, cuts):
    metrics = samples.columns[samples.columns.index("avg_L"):samples.columns.index("method")]
    grouped = samples.group_by("shot_number").agg(
        pl.col(metrics).mean(), pl.len().alias("sample_count"),
        pl.col("avg_motion").count().alias("motion_pairs"),
        pl.col("method","fps","width","hz","video_sha256").first()
    ).with_columns(
        hue_strength=(pl.col("hue_x")**2+pl.col("hue_y")**2).sqrt()
    ).with_columns(
        avg_hue=pl.when(pl.col("hue_strength")>1e-6).then(
            pl.arctan2("hue_y","hue_x").degrees().mod(360))
    )
    base = cuts.select([k for k in ("shot_number","start_time","end_time","duration",
                                    "keyframe_path") if k in cuts.columns])
    return base.join(grouped, on="shot_number", how="left", validate="1:1").sort("shot_number")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "cuts", "signals", "metrics"):
        p.add_argument(name, type=Path)
    p.add_argument("--hz", type=int, default=2)
    p.add_argument("--width", type=int, default=160)
    args = p.parse_args()
    if args.signals.exists() or args.metrics.exists() or args.signals.resolve()==args.metrics.resolve():
        p.error("Choose two distinct new output files")
    cuts = pl.read_parquet(args.cuts)
    samples = extract(args.video, cuts, args.hz, args.width)
    results = aggregate(samples, cuts)
    for path, df in [(args.signals,samples),(args.metrics,results)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            df.write_parquet(stream)
        print(path, df.shape)
