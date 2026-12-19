"""Group subtitle cues by midpoint on a fixed grid, preserving gaps."""
import json
import re
import sys
from pathlib import Path

from src.catalog import read_segments, digest


def windows(cues, seconds=20):
    bins = {}
    for i, a, b, text in cues:
        body = " ".join(re.sub(r"<[^>]*>", "", text).split())
        if not body:
            continue
        start = (a+b) // (2_000_000*seconds) * seconds
        row = bins.setdefault(start, dict(start=start, end=start+seconds,
                                           anchor=(a+b)/2e6, cues=[], text=""))
        row["cues"].append(i)
        row["text"] = (row["text"] + " " + body).strip()
    return [bins[k] for k in sorted(bins)]


if __name__ == "__main__":
    source, folder = map(Path, sys.argv[1:])
    config = dict(encoding="utf-8-sig", offset_us=0)
    rows = windows(read_segments(source, "cue", config))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "windows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    (folder / "source.json").write_text(json.dumps(dict(sha256=digest(source), **config,
                                                        seconds=20)), encoding="utf8")
    print(len(rows))
