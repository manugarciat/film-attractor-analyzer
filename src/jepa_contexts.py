"""Prepare 16-frame visual contexts in shot order with a single decode pass."""
import json
from pathlib import Path
import cv2
import numpy as np
import polars as pl
from .catalog import digest


def window(a, b, duration, fps):
    mid = min(max((a+b)/2, 2), duration-2)
    return [round((mid-2+(i+.5)/4)*fps) for i in range(16)]


if __name__ == "__main__":
    out = Path("data/representations/md_jepa")
    out.mkdir(exist_ok=True)
    film = Path("data/processed/mulholland_drive_v2.parquet")
    video = Path("data/raw/mulholland_drive.mp4")
    shots = pl.read_parquet(film)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert fps == shots["fps"][0] and shots["shot_number"].to_list()==list(range(len(shots)))
    rows, targets = [], {}
    for i,(a,b) in enumerate(shots.select("start_time","end_time").iter_rows()):
        indices = window(a,b,shots["end_time"][-1],fps)
        rows.append(dict(shot=i, frames=indices, inside=indices[0]>=a*fps and indices[-1]<b*fps))
        for j,n in enumerate(indices):
            targets.setdefault(n,[]).append((i,j))
    frames = np.lib.format.open_memmap(out/"frames.npy",mode="w+",dtype=np.uint8,shape=(len(rows),16,256,256,3))
    for n in range(max(targets)+1):
        if not cap.grab():
            raise IOError(n)
        if n in targets:
            ok,frame=cap.retrieve()
            if not ok:
                raise IOError(n)
            h,w=frame.shape[:2]
            side=min(h,w)
            y,x=(h-side)//2,(w-side)//2
            rgb=cv2.resize(frame[y:y+side,x:x+side],(256,256),interpolation=cv2.INTER_AREA)[:,:,::-1]
            for i,j in targets[n]:
                frames[i,j]=rgb
    cap.release()
    frames.flush()
    (out/"contexts.json").write_text(json.dumps(dict(video=digest(video),metrics=digest(film),fps=fps,rows=rows)))
