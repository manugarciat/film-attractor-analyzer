"""Register existing shot metrics or SRT tracks and rebuild a local DuckDB index."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import polars as pl


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local(root, uri):
    path = (root / uri).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside data directory: {uri}")
    return path


def timestamp(value):
    match = re.fullmatch(r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})", value)
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {value}")
    h, m, s, ms = map(int, match.groups())
    return ((h * 60 + m) * 60 + s) * 1_000_000 + ms * 1000


def read_segments(path, kind, config):
    if kind == "shot":
        df = pl.read_parquet(path, columns=["shot_number", "start_time", "end_time"])
        last = 0
        for i, (number, start, end) in enumerate(df.iter_rows()):
            a, b = round(start * 1e6), round(end * 1e6)
            if number != i or a < last or b <= a:
                raise ValueError(f"Invalid shot {number}")
            last = b
            yield i, a, b, None
    elif kind == "cue":
        text = path.read_text(encoding=config["encoding"]).strip()
        for i, block in enumerate(re.split(r"\n[ \t]*\n+", text), 1):
            label, times, body = block.split("\n", 2)
            a, b = [timestamp(x.strip()) + config["offset_us"] for x in times.split("-->")]
            if not label.isdecimal() or not body.strip() or a < 0 or b <= a:
                raise ValueError(f"Invalid cue {i}")
            yield i, a, b, body
    else:
        raise ValueError(f"Unknown segment type: {kind}")


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def identifier(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def register(root, work, title, edition, video, source, language=None, offset_us=0,
             encoding="utf-8-sig", params=None, revision="unknown"):
    """Snapshot an existing result. Import time is distinct from extraction time."""
    if params is not None and not isinstance(params, dict):
        raise ValueError("Expected a JSON object for params")
    video, source = local(root, video), local(root, source)
    kind = {".parquet": "shot", ".srt": "cue"}[source.suffix.lower()]
    if kind == "cue" and not language:
        raise ValueError("Specify subtitle language")
    if kind == "shot" and (language or offset_us):
        raise ValueError("Language and offset apply to SRT only")
    config = {"params": params or {}, "offset_us": offset_us}
    if kind == "cue":
        config["encoding"] = encoding
    record = dict(schema=1, work=work, title=title, edition=edition,
                  video=video.relative_to(root.resolve()).as_posix(),
                  video_hash=digest(video), source_hash=digest(source),
                  kind=kind, language=language, config=config, revision=revision)
    key = identifier(record)
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    dest = runs / key
    if dest.exists():
        if load(dest)[0] != record:
            raise ValueError("Conflicting manifest")
        return key
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        output = stage / filename(kind)
        shutil.copyfile(source, output)
        if digest(output) != record["source_hash"]:
            raise ValueError("Source changed while copying")
        if not list(read_segments(output, kind, config)):
            raise ValueError("Empty input")
        manifest = dict(record=record, imported=datetime.now(timezone.utc).isoformat())
        (stage / "manifest.json").write_text(encode(manifest), encoding="utf8")
        stage.rename(dest)
    return key


def filename(kind):
    return {"shot": "metrics.parquet", "cue": "track.srt"}[kind]


def load(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    r = manifest["record"]
    if r["schema"] != 1 or identifier(r) != folder.name:
        raise ValueError(f"Invalid manifest: {folder}")
    if digest(folder / filename(r["kind"])) != r["source_hash"]:
        raise ValueError(f"Changed snapshot: {folder}")
    return r, manifest["imported"]


def rebuild(root):
    root = root.resolve()
    folders = sorted(p for p in (root / "runs").glob("*") if p.is_dir())
    if not folders:
        raise ValueError("No manifests to index")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "catalog.duckdb"
        with duckdb.connect(str(target)) as db:
            db.execute(Path(__file__).with_suffix(".sql").read_text(encoding="utf8"))
            works, editions, hashes = {}, {}, {}
            for folder in folders:
                r, created = load(folder)
                key, kind, cfg = folder.name, r["kind"], r["config"]
                w, e, video = r["work"], r["edition"], r["video"]
                if video not in hashes:
                    hashes[video] = digest(local(root, video))
                if hashes[video] != r["video_hash"]:
                    raise ValueError(f"Video changed: {video}")
                if works.setdefault(w, r["title"]) != r["title"]:
                    raise ValueError(f"Conflicting title: {w}")
                if editions.setdefault(e, w) != w:
                    raise ValueError(f"Conflicting edition: {e}")
                db.execute("INSERT OR IGNORE INTO works VALUES (?,?)", [w, r["title"]])
                db.execute("INSERT OR IGNORE INTO editions VALUES (?,?,?,NULL)", [e, w, e])
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                           [key, e, "import_" + kind, "1", r["revision"], encode(cfg), created])
                path = folder / filename(kind)
                uri = path.relative_to(root).as_posix()
                assets = [("video", video, hashes[video], None, 0)]
                if kind == "cue":
                    assets.append(("subtitle", uri, r["source_hash"], r["language"], cfg["offset_us"]))
                else:
                    db.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?)",
                               [key, key, "metrics", uri, r["source_hash"], "shots-v1"])
                for asset in assets:
                    aid = identifier([e, asset])
                    db.execute("INSERT OR IGNORE INTO assets VALUES (?,?,?,?,?,?,?)", [aid, e, *asset])
                    db.execute("INSERT INTO run_assets VALUES (?,?,?)", [key, aid, e])
                rows = list(read_segments(path, kind, cfg))
                db.executemany("INSERT INTO segments VALUES (?,?,?,?,?,?)",
                               [(f"{key}:{i}", key, kind, i, a, b) for i, a, b, _ in rows])
                if kind == "cue":
                    db.executemany("INSERT INTO cue_text VALUES (?,?)",
                                   [(f"{key}:{i}", text) for i, _, _, text in rows])
            print(db.execute("SELECT kind,count(*) FROM segments GROUP BY kind").fetchall())
        os.replace(target, root / "catalog.duckdb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="action", required=True)
    add = commands.add_parser("register")
    for field in ("work", "title", "edition", "video", "source"):
        add.add_argument("--" + field, required=True)
    add.add_argument("--language")
    add.add_argument("--encoding", default="utf-8-sig")
    add.add_argument("--offset-us", type=int, default=0)
    add.add_argument("--params", type=json.loads)
    add.add_argument("--revision", default="unknown")
    commands.add_parser("rebuild")
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(register(**args))
    else:
        rebuild(**args)
