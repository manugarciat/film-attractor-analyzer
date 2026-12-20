"""Sequential visual-v2 analysis from AdaptiveDetector cuts."""
from pathlib import Path
import cv2 as cv
import numpy as np
import polars as pl

from .visual import extract, aggregate


def palette(path):
    frame = cv.imread(str(path))
    pixels = cv.resize(frame, (50,50), interpolation=cv.INTER_AREA).reshape(-1,3)
    cv.setRNGSeed(42)
    _, labels, centers = cv.kmeans(pixels.astype("f"), 5, None,
        (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0), 3, cv.KMEANS_PP_CENTERS)
    order = np.argsort(-np.bincount(labels.ravel()))
    return ["#%02x%02x%02x" % tuple(centers[i,::-1].round().astype(int)) for i in order]


def analyze(video, intervals, signals, film):
    video = Path(video)
    cap = cv.VideoCapture(str(video))
    fps = cap.get(cv.CAP_PROP_FPS)
    cap.release()
    frames = np.rint(np.asarray(intervals)*fps).astype(int)
    folder = film.parent / (video.stem + "_keyframes")
    paths = [(folder / f"shot_{i:04d}_frame_{(a+b)//2}.jpg").resolve().as_posix()
             for i,(a,b) in enumerate(frames)]
    cuts = pl.DataFrame(dict(shot_number=range(len(paths)), start_time=frames[:,0]/fps,
                             end_time=frames[:,1]/fps, duration=(frames[:,1]-frames[:,0])/fps,
                             keyframe_path=paths))
    samples = extract(video,cuts,keyframes=folder)
    result = aggregate(samples,cuts).with_columns(
        pl.Series("color_palette", [palette(p) for p in paths]))
    for data, dest in [(samples,signals),(result,film)]:
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(".parquet.tmp")
        data.write_parquet(tmp)
        tmp.replace(dest)
    return result.height, samples.height
