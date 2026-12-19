"""Compare editing units with elapsed screen time from a registered shot run."""
import argparse
import math
from bisect import bisect_right, bisect_left
from pathlib import Path

import duckdb
import polars as pl

from .catalog import digest, local


def windows(rows, unit, size, step, features):
    """Full windows only, on a continuous timeline. Times in integer microseconds."""
    if unit not in ("shots", "seconds") or min(size, step) <= 0:
        raise ValueError("Expected positive size and step")
    starts = [r["start_us"] for r in rows]
    ends = [r["end_us"] for r in rows]
    if not rows or starts[0] != 0 or starts[1:] != ends[:-1] or any(
            a >= b for a, b in zip(starts, ends)):
        raise ValueError("Expected contiguous shots from zero")
    if any(not math.isfinite(r[f]) for r in rows for f in features):
        raise ValueError("Non-finite feature")
    scale = 1 if unit == "shots" else 1_000_000
    limit = len(rows) if unit == "shots" else ends[-1]
    for x in range(0, limit - size * scale + 1, step * scale):
        if unit == "shots":
            a, b = starts[x], ends[x + size - 1]
        else:
            a, b = x, x + size * scale
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        group = rows[lo:hi]
        overlap = [min(b, r["end_us"]) - max(a, r["start_us"]) for r in group]
        out = dict(start_us=a, end_us=b, shot_ids=[r["segment_id"] for r in group],
                   overlap_us=overlap, shot_count=len(group),
                   cuts_inside=len(group) - 1)
        for f in features:
            out["shot_mean_" + f] = sum(r[f] for r in group) / len(group)
            out["time_mean_" + f] = sum(r[f] * t for r, t in zip(group, overlap)) / (b - a)
        yield out


def analyze(root, run, unit, size, step, features):
    with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
        artifact = db.execute("""SELECT uri,sha256 FROM artifacts
            WHERE run_id=? AND kind='metrics'""", [run]).fetchone()
        if not artifact:
            raise ValueError("Unknown metrics run")
        path = local(root, artifact[0])
        if digest(path) != artifact[1]:
            raise ValueError("Changed metrics")
        df = pl.read_parquet(path, columns=["shot_number", *features])
        segments = db.execute("""SELECT segment_id,ordinal,start_us,end_us
            FROM segments WHERE run_id=? AND kind='shot' ORDER BY ordinal""", [run]).fetchall()
    if len(segments) != df.height:
        raise ValueError("Shot count mismatch")
    rows = []
    for (sid, i, a, b), r in zip(segments, df.iter_rows(named=True)):
        if r["shot_number"] != i:
            raise ValueError("Shot order mismatch")
        rows.append(dict(r, segment_id=sid, start_us=a, end_us=b))
    result = list(windows(rows, unit, size, step, features))
    if not result:
        raise ValueError("Window exceeds film length")
    return pl.DataFrame(result).with_columns(
        run_id=pl.lit(run), unit=pl.lit(unit), size=pl.lit(size), step=pl.lit(step),
        method=pl.lit("overlap-v1"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--run", required=True)
    cli.add_argument("--unit", required=True, choices=["shots", "seconds"])
    cli.add_argument("--size", type=int, required=True)
    cli.add_argument("--step", type=int, required=True)
    cli.add_argument("--features", nargs="+", default=["avg_L"])
    cli.add_argument("--output", type=Path, required=True)
    args = vars(cli.parse_args())
    target = args.pop("output")
    frame = analyze(**args)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        frame.write_parquet(stream)
    print(target, frame.height)
