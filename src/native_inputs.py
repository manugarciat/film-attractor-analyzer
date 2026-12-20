"""Associate the first cue of each window with the corresponding shot keyframe."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def inputs(shots, windows):
    ends = shots["end_time"].to_numpy()
    rows = []
    for w in windows:
        i = int(np.searchsorted(ends, w["anchor"], side="right"))
        if i >= len(ends) or w["anchor"] < shots["start_time"][i]:
            raise ValueError("Cue outside film")
        rows.append(dict(shot=shots["shot_number"][i], path=shots["keyframe_path"][i],
                         text=w["text"], start=w["start"]))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("film", "dialogue", "folder"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    windows = json.loads((args.dialogue / "windows.json").read_text(encoding="utf8"))
    args.folder.mkdir(exist_ok=True, parents=True)
    rows = inputs(pl.read_parquet(args.film), windows)
    (args.folder / "inputs.json").write_text(json.dumps(rows), encoding="utf8")
