"""Publish a compact time series beside a visual-v2 metrics file."""
import argparse
from pathlib import Path

import polars as pl


def publish(signals, metrics):
    samples = pl.read_parquet(signals)
    shots = pl.read_parquet(metrics)
    for k in ("method", "video_sha256", "fps", "width", "hz"):
        if samples[k].n_unique() != 1 or shots[k].unique().to_list() != [samples[k][0]]:
            raise ValueError(f"Incompatible {k}")
    if samples["method"][0] != "visual-v2" or not samples["time_us"].is_sorted():
        raise ValueError("Expected ordered visual-v2 signals")
    checked = samples.join(shots.select("shot_number","start_time","end_time"),
                           on="shot_number", how="left", validate="m:1")
    if checked.filter(pl.col("start_time").is_null() |
                      (pl.col("time_us") < (pl.col("start_time")*1e6).round()) |
                      (pl.col("time_us") >= (pl.col("end_time")*1e6).round())).height:
        raise ValueError("Shot timing mismatch")
    out = metrics.with_suffix(".signals.json")
    samples.select("time_us","shot_number","on_grid","avg_L","edge_density",
                   "avg_motion","chroma_lab","entropy_L_bits").write_json(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals",type=Path)
    parser.add_argument("metrics",type=Path)
    print(publish(**vars(parser.parse_args())))
