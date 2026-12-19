"""Sequential, shot-independent samples for constant-frame-rate proxies."""
import argparse
import subprocess
import warnings
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from .catalog import digest


def extract(video, hz=2, width=160):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0 < hz <= fps or width < 2 or count < 1:
            raise ValueError("Expected a readable CFR proxy and valid sampling rate")
        height = round(width * cap.get(4) / cap.get(3))
        rows = []
        target = 0
        prev = None
        index = -1
        while cap.grab():
            index += 1
            if index < target - 1:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise IOError(f"Could not decode frame {index}")
            small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if index == target:
                lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
                L, a, b, _ = cv2.mean(lab)
                delta = None if prev is None else cv2.mean(cv2.absdiff(gray, prev))[0]
                edges = cv2.Canny(gray, 50, 150)
                rows.append((index, round(index * 1e6 / fps), L / 2.55, a-128, b-128,
                             cv2.countNonZero(edges) / edges.size, delta))
                target = round(len(rows) * fps / hz)
            prev = gray
        if index + 1 != count:
            duration = float(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=duration", "-of", "csv=p=0", str(video)
            ]))
            if not rows or abs(duration * fps - (index + 1)) > 1.01:
                raise IOError(f"Unexpected frame count: {index + 1} vs {count}")
            warnings.warn(f"Decoded {index + 1} frames, container reports {count}")
        return pl.DataFrame(rows, orient="row", infer_schema_length=None,
            schema=["frame", "time_us", "L", "a", "b", "edge_density", "prev_frame_mae"]
        ).with_columns(fps=pl.lit(fps), hz=pl.lit(hz), width=pl.lit(width),
                       video_sha256=pl.lit(digest(video)), method=pl.lit("cfr-v1"))
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--hz", type=int, default=2)
    p.add_argument("--width", type=int, default=160)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists")
    df = extract(args.video, args.hz, args.width)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        df.write_parquet(out)
    print(df.shape)
