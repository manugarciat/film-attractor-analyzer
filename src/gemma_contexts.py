"""Prepare film-centred four-second contexts for EmbeddingGemma 2."""
import json
import re
import subprocess
from pathlib import Path

import cv2
import polars as pl

from .catalog import read_segments, digest

if __name__ == "__main__":
    root = Path("data")
    out = root / "representations/md_gemma2"
    out.mkdir(exist_ok=True)
    video = root / "raw/mulholland_drive.mp4"
    srt = video.with_suffix(".srt")
    film = root / "processed/mulholland_drive_v2.parquet"
    shots = pl.read_parquet(film)
    cues = list(read_segments(srt, "cue", dict(encoding="cp1252", offset_us=0)))
    rows = []
    targets = set()
    for n, a, b, fps in shots.select("shot_number","start_time","end_time","fps").iter_rows():
        t = min(max((a+b)/2, 2), shots["end_time"][-1]-2)
        frames = [round((t+x)*fps) for x in (-4/3, 0, 4/3)]
        targets.update(frames)
        text = " ".join(re.sub("<[^>]*>", "", body).replace("\n"," ") for _, start, end, body in cues
                        if start < (t+2)*1e6 and end > (t-2)*1e6)
        rows.append(dict(shot=n, frames=frames, start=t-2, text=text))
    cap = cv2.VideoCapture(str(video))
    for i in range(max(targets)+1):
        if not cap.grab():
            raise IOError(i)
        if i in targets:
            ok, frame = cap.retrieve()
            if not ok or not cv2.imwrite(str(out/f"{i}.jpg"),frame):
                raise IOError(i)
    cap.release()
    subprocess.run(["ffmpeg","-v","error","-y","-i",video,"-vn","-ac","1","-ar","16000","-f","f32le",out/"audio.raw"],check=True)
    manifest = dict(video=digest(video),srt=digest(srt),metrics=digest(film),rows=rows)
    (out/"contexts.json").write_text(json.dumps(manifest),encoding="utf8")
    print(len(rows),sum(bool(r["text"]) for r in rows))
