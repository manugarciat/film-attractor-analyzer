"""Import a local film into Frames. Run from the analyzer root."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import polars as pl

from src.catalog import digest, read_segments, register, rebuild


def slug(title):
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    name = re.sub("[^a-z0-9]+", "_", ascii_title.lower()).strip("_")
    if not name or name.endswith("_v2") or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]",name):
        raise ValueError("Choose a different --name without a _v2 suffix")
    return name


def load_subtitles(path):
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def import_film(video, name, srt, visual_only, comfy, native, sequential=False):
    title = name or video.stem
    key = slug(title)
    video = video.resolve(strict=True)
    if visual_only and (srt or native):
        raise ValueError("Choose --visual-only or subtitles")
    if not visual_only and srt is None:
        srt = next((p for p in [video.with_suffix(".srt"), video.with_suffix(".es.srt")] if p.is_file()), None)
    if native and not srt:
        raise ValueError("--native needs a matching SRT")
    root = Path("data")
    raw, out, temp = [root / folder for folder in ["raw","processed","temporal"]]
    job = root / "representations" / key
    proxy = raw / (key+"_analysis.mp4")
    cuts = out / (key+"_analysis.parquet")
    film = out / (key+"_analysis_v2.parquet")
    signals = temp / (key+"_visual.parquet")
    audio = temp / (key+"_audio.parquet")
    track = job / "track.srt"
    visual, dialogue, joint = [job / d for d in ["clip","dialogue","native"]]
    python = comfy / "python_embeded/python.exe"
    weights = comfy / "ComfyUI/models/clip_vision/clip_vision_h.safetensors"
    config = dict(video=str(video), video_hash=digest(video), title=title,
                  srt_hash=digest(srt) if srt else None, native=native, comfy=str(comfy))
    if sequential:
        config["sequential"] = True
    status = job / "import.json"
    if status.exists():
        if json.loads(status.read_text()) != config:
            raise ValueError("Different inputs. Choose a new --name.")
    else:
        for manifest in (root / "runs").glob("*/manifest.json"):
            existing = json.loads(manifest.read_text(encoding="utf8"))["record"]
            if existing["work"] == key or existing["edition"] == key+"_analysis":
                raise FileExistsError("Already registered. Choose a new --name.")
        if any(p.exists() for p in [job,proxy,cuts,film,signals,audio,out/(cuts.stem+"_keyframes")]):
            raise FileExistsError("Name already in use. Choose a new --name.")
        for d in (raw,out,temp,job):
            d.mkdir(exist_ok=True,parents=True)
        status.write_text(json.dumps(config))
    if not python.exists() or not weights.exists():
        raise FileNotFoundError("Check --comfy and CLIP Vision H weights")
    if srt:
        track.write_text(load_subtitles(srt).replace("\r\n","\n").replace("\r","\n"), encoding="utf8", newline="\n")
        if not list(read_segments(track,"cue",dict(encoding="utf8",offset_us=0))):
            raise ValueError("Empty SRT")

    def stage(label, outputs, *args):
        flag = job / (label+".ok")
        if flag.exists() and all(p.is_file() for p in outputs):
            return
        print(">>>", label, flush=True)
        subprocess.run(list(map(str,args)), check=True,
                       env={**os.environ,"PYTHONUTF8":"1","HF_HUB_OFFLINE":"1"})
        if not all(p.is_file() for p in outputs):
            raise RuntimeError(f"Missing output for {label}")
        flag.touch()

    py = sys.executable
    work = job / "proxy.mp4"
    if not proxy.exists():
        stage("proxy", [work], "ffmpeg","-v","error","-y","-i",video,
              "-map","0:v:0","-map","0:a:0?","-vf","scale='min(640,iw)':-2",
              "-fps_mode","cfr","-pix_fmt","yuv420p","-c:v","libx264","-c:a","aac","-ac","2","-af","aresample=async=1:first_pts=0",
              "-movflags","+faststart",work)
        work.rename(proxy)
    if sequential:
        if not ((job / "visual.ok").exists() and film.exists() and signals.exists()):
            from src.detectors.rhythm_detector import detect_shots
            from src.sequence import analyze
            intervals = detect_shots(str(proxy))
            if not intervals:
                raise ValueError("Cut detection failed")
            analyze(proxy, intervals, signals, film)
            (job / "visual.ok").touch()
    else:
        stage("cuts",[cuts],py,"src/main.py","--video",proxy.name,"--save-keyframes")
        if not (job / "visual.ok").exists():
            from src.visual import extract, aggregate
            print(">>> visual", flush=True)
            base = pl.read_parquet(cuts)
            samples = extract(proxy,base,hz=2,width=160)
            samples.write_parquet(signals)
            aggregate(samples,base).write_parquet(film)
            (job / "visual.ok").touch()
    sound = subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0",
                                    "-show_entries","stream=index","-of","csv=p=0",str(proxy)]).strip()
    if sound:
        stage("audio",[audio],py,"-m","src.audio",proxy,audio)
    stage("signals",[film.with_suffix(".signals.json")],py,"-m","src.publish_signals",signals,film,
          *(["--audio",audio] if sound else []))
    stage("prepare",[visual/"frames.csv"],py,"src/neighbors.py","prepare",film,visual)
    stage("clip",[visual/"manifest.json",visual/"vectors.npy"],python,"src/clip_worker.py",visual,weights)
    stage("neighbors",[film.with_suffix(".neighbors.json"),film.with_suffix(".similarity.bin")],
          py,"src/neighbors.py","publish",film,visual)
    extra = []
    if srt:
        stage("dialogue",[dialogue/"windows.json"],py,"-m","src.dialogue",track,dialogue)
        if len(json.loads((dialogue/"windows.json").read_text(encoding="utf8"))) >= 11:
            stage("text",[dialogue/"manifest.json",dialogue/"vectors.npy"],python,"src/qwen_worker.py",dialogue)
            extra.append(dialogue)
            if native:
                stage("pairs",[joint/"inputs.json"],py,"-m","src.native_inputs",film,dialogue,joint)
                stage("native",[joint/"manifest.json",joint/"vectors.npy"],python,
                      "src/native_worker.py",joint,comfy/"ComfyUI")
                extra.extend(["--native",joint])
        else:
            print("Fewer than 11 windows. Publishing visual maps only.")
    if pl.read_parquet(film, columns=["shot_number"]).height >= 11:
        stage("maps",[film.with_suffix(".maps.json")],py,"-m","src.maps",film,visual,*extra)
    else:
        print("Fewer than 11 shots. Skipping maps.")
    if not (job/"catalog.ok").exists():
        for source in ([film] if sequential else [cuts,film])+([track] if srt else []):
            register(root,key,title,key+"_analysis",proxy.relative_to(root),source.relative_to(root),
                     language="es" if source == track else None, revision="sequence-v1" if sequential else "import-v1")
        rebuild(root)
        (job/"catalog.ok").touch()
    print("Frames:",film.name,"| MP4:",proxy.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video",type=Path)
    cli.add_argument("--name")
    cli.add_argument("--srt",type=Path)
    cli.add_argument("--visual-only",action="store_true")
    cli.add_argument("--sequential", action="store_true", help="Extract v2 and keyframes without legacy v1")
    cli.add_argument("--native",action="store_true")
    cli.add_argument("--comfy",type=Path,default=Path("D:/ComfyUI_windows_portable"))
    import_film(**vars(cli.parse_args()))
