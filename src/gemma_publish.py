"""Publish Gemma neighbors and audit retrieval from actual audio to translated cues."""
import json
from pathlib import Path

import numpy as np
from .neighbors import nearest
from .catalog import digest


def ranks(audio, text, captions):
    unique, first, inverse = np.unique(captions, return_index=True, return_inverse=True)
    scores = audio @ text[first].T
    actual = scores[np.arange(len(scores)), inverse]
    return 1 + (scores > actual[:,None]).sum(1), len(unique)


if __name__ == "__main__":
    folder = Path("data/representations/md_gemma2")
    film = Path("data/processed/mulholland_drive_v2.parquet")
    context = json.loads((folder/"contexts.json").read_text())
    if digest(film) != context["metrics"]:
        raise ValueError("Metrics changed")
    rows = context["rows"]
    ids = [i for i,r in enumerate(rows) if r["text"]]
    def load(mode):
        return np.load(folder/(mode+".npy"))
    rank, n = ranks(load("audio")[ids],load("text")[ids],[rows[i]["text"] for i in ids])
    print("captions",len(ids),"unique",n,"top1",sum(rank==1),"top10",sum(rank<=10),"median",np.median(rank))
    control, _ = ranks(np.roll(load("audio")[ids],37,axis=0),load("text")[ids],[rows[i]["text"] for i in ids])
    print("shift37",sum(control==1),sum(control<=10),np.median(control))
    views = {}
    for mode in ("image","audio","joint","sequence","subtitles"):
        x = load(mode)
        if x.shape != (len(rows),768):
            raise ValueError(mode)
        views[mode] = {r["shot"]:[[rows[j]["shot"],s] for j,s in hits]
                       for r,hits in zip(rows, nearest(x),strict=True)}
    for a,b in [("image","joint"),("joint","sequence"),("sequence","subtitles")]:
        left,right = [np.array([[j for j,s in hits[:10]] for hits in views[m].values()]) for m in (a,b)]
        idx = ids if b=="subtitles" else range(len(rows))
        print(a,b,len(idx),sum(left[idx,0]!=right[idx,0]),np.mean([len(set(left[i])&set(right[i])) for i in idx]))
    tmp = film.with_suffix(".gemma.tmp")
    tmp.write_text(json.dumps(dict(views=views, cues={r["shot"]:r["text"] for r in rows}),separators=(",",":")))
    tmp.replace(film.with_suffix(".gemma.json"))
