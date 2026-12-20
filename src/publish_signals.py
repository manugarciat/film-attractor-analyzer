"""Publish a compact time series beside a visual-v2 metrics file."""
import argparse
from pathlib import Path

import polars as pl


def publish(signals, metrics, audio=None):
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
    export = samples.select("time_us","shot_number","on_grid","avg_L","edge_density",
                   "avg_motion","chroma_lab","entropy_L_bits")
    if audio:
        track = pl.read_parquet(audio)
        if (track["video_sha256"].unique().to_list() != [samples["video_sha256"][0]]
                or track["method"].unique().to_list() != ["audio-v1"]
                or samples["hz"][0] != 2 or not track["time_us"].is_sorted()):
            raise ValueError("Incompatible audio")
        # The visual grid snaps to the nearest frame, e.g. at 24000/1001 fps.
        # Only associate nominal grid points, never supplemental short-shot samples.
        export = export.with_columns(
            pl.when(pl.col("on_grid"))
              .then(((pl.col("time_us") + 250000) // 500000) * 500000)
              .alias("_audio_us"))
        tolerance = 500000 / samples["fps"][0] + 1
        if export.filter((pl.col("time_us") - pl.col("_audio_us")).abs() > tolerance).height:
            raise ValueError("Visual sample outside nearest-frame tolerance")
        export = export.join(track.select(pl.col("time_us").alias("_audio_us"), "audio_rms", "audio_peak",
            "audio_dbfs", "centroid_hz", "spectral_flux"), on="_audio_us", how="left",
            validate="m:1", maintain_order="left").drop("_audio_us")
        if export.filter(pl.col("on_grid") & pl.col("audio_rms").is_null()).height:
            raise ValueError("Audio needs a matching 500 ms grid")
    export.write_json(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals",type=Path)
    parser.add_argument("metrics",type=Path)
    parser.add_argument("--audio",type=Path)
    print(publish(**vars(parser.parse_args())))
