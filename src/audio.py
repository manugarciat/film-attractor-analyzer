"""Stereo energy and spectrum on contiguous 500 ms windows."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from .catalog import digest

RATE = 24000
BLOCK = RATE // 2
FFT = 1200
WINDOW = np.hanning(FFT)[None, :, None]
FREQ = np.fft.rfftfreq(FFT, 1/RATE)


def measure(samples, last=None):
    rms = np.sqrt(np.mean(samples.astype(float)**2))
    result = dict(audio_rms=float(rms), audio_peak=float(np.abs(samples).max()),
                  audio_dbfs=float(20*np.log10(max(rms,1e-6))),
                  centroid_hz=None, spectral_flux=None)
    if rms <= 1e-6 or len(samples) < FFT:
        return result, None
    frames = samples[:len(samples)//FFT*FFT].reshape(-1,FFT,2)
    spectrum = np.abs(np.fft.rfft(frames*WINDOW, axis=1)).mean(axis=(0,2))
    if not spectrum.sum():
        return result, None
    spectrum /= spectrum.sum()
    result["centroid_hz"] = float(spectrum @ FREQ)
    if last is not None:
        result["spectral_flux"] = float(np.maximum(spectrum-last,0).sum())
    return result, spectrum


def extract(video):
    info = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-show_entries","stream=codec_type,start_time,channels",
        "-of","json",str(video)]))["streams"]
    audio = next(s for s in info if s["codec_type"]=="audio")
    picture = next(s for s in info if s["codec_type"]=="video")
    if audio["channels"]!=2 or abs(float(audio["start_time"])-float(picture["start_time"]))>1/RATE:
        raise ValueError("Expected stereo audio aligned with video start")
    cmd = ["ffmpeg","-nostdin","-v","error","-i",str(video),"-map","0:a:0",
           "-ar",str(RATE),"-f","f32le","pipe:1"]
    rows = []
    last = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while block := p.stdout.read(BLOCK*8):
            samples = np.frombuffer(block, dtype="<f4").reshape(-1,2)
            values, last = measure(samples,last)
            start = len(rows)*500000
            rows.append(dict(time_us=start,end_us=start+round(len(samples)*1e6/RATE),**values))
        if p.wait() or not rows:
            raise IOError("Audio decode failed")
    return pl.DataFrame(rows,infer_schema_length=None).with_columns(
        method=pl.lit("audio-v1"),video_sha256=pl.lit(digest(video)),hz=pl.lit(2))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new output file")
    result=extract(args.video)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("xb") as stream:
        result.write_parquet(stream)
    print(result.shape)
