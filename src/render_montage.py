"""Render a local montage.json against the matching analysis MP4."""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import polars as pl


def cuts(recipe, shots):
    clips = recipe["clips"]
    if recipe["version"] != 1 or not 1 <= len(clips) <= 128:
        raise ValueError("Expected 1 to 128 clips in version 1")
    for clip in clips:
        a, b = shots[clip["shot"]]
        start, end = float(clip["start"]), float(clip["end"])
        if not (math.isfinite(start) and math.isfinite(end) and
                a-1e-6 <= start < end <= b+1e-6):
            raise ValueError("Cut outside shot")
        yield start, end-start


def render(recipe, dest, root=Path("data")):
    film = recipe["film"]
    if not re.fullmatch(r"[a-z0-9_]+_v2[.]parquet",film):
        raise ValueError("Invalid film")
    video = root/"raw"/(film.removesuffix("_v2.parquet")+".mp4")
    table = pl.read_parquet(root/"processed"/film,columns=["shot_number","start_time","end_time"])
    shots = {i:(a,b) for i,a,b in table.iter_rows()}
    args = ["ffmpeg","-nostdin","-v","error","-n"]
    streams = []
    for i,(start,length) in enumerate(cuts(recipe,shots)):
        args.extend(["-ss",f"{start:.6f}","-t",f"{length:.6f}","-i",str(video)])
        streams.append(f"[{i}:v:0][{i}:a:0]")
    graph = "".join(streams)+f"concat=n={len(streams)}:v=1:a=1[v][a]"
    subprocess.run(args+["-filter_complex",graph,"-map","[v]","-map","[a]",
                         "-c:v","libx264","-crf","17","-c:a","aac","-movflags","+faststart",
                         "-f","mp4",str(dest)],check=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    render(json.loads(args.recipe.read_text(encoding="utf8")),args.output)
