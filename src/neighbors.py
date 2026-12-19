"""Prepare keyframes or publish exact cosine neighbors for one film."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def nearest(matrix, k=20):
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite matrix")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit vectors")
    for start in range(0, len(matrix), 256):
        scores = matrix[start:start + 256] @ matrix.T
        for i, row in enumerate(scores, start):
            row[i] = -np.inf
            order = np.argsort(-row, kind="stable")[:min(k, len(row) - 1)]
            yield [(int(j), round(float(row[j].clip(-1, 1)), 6)) for j in order]


def publish_matrix(dest, ids, matrix, meta):
    """Row-major little-endian float32, with a length-prefixed JSON header."""
    header = json.dumps(dict(version=1, ids=ids, model=meta["model"],
                             sha256=meta["sha256"])).encode()
    header += b" " * (-len(header) % 4)
    temp = dest.with_suffix(".bin.tmp")
    with temp.open("wb") as stream:
        stream.write(len(header).to_bytes(4, "little"))
        stream.write(header)
        for start in range(0, len(ids), 256):
            block = matrix[start:start + 256] @ matrix.T
            np.clip(block, -1, 1).astype("<f4", copy=False).tofile(stream)
    temp.replace(dest)


def run(action, film, folder):
    frames = pl.read_parquet(film, columns=["shot_number", "keyframe_path"])
    ids = frames["shot_number"].to_list()
    if not ids or len(set(ids)) != len(ids) or None in ids:
        raise ValueError("Invalid shot IDs")
    if action == "prepare":
        folder.mkdir(parents=True, exist_ok=False)
        frames.write_csv(folder / "frames.csv")
        return
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    matrix = np.load(folder / "vectors.npy", allow_pickle=False)
    if matrix.shape != (len(ids), meta["config"]["projection_dim"]):
        raise ValueError("Wrong vector dimensions")
    hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest()
              for p in frames["keyframe_path"]]
    if meta["inputs"] != list(map(list, zip(ids, hashes))):
        raise ValueError("Keyframes changed since encoding")
    rows = {i: [[ids[j], score] for j, score in hits]
            for i, hits in zip(ids, nearest(matrix), strict=True)}
    frames.select("shot_number").with_columns(
        pl.Series("keyframe_sha256", hashes),
        pl.lit(meta["sha256"]).alias("model_sha256"),
        pl.Series("embedding", matrix),
    ).write_parquet(folder / "embeddings.parquet")
    dest = film.with_suffix(".neighbors.json")
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(dict(model=meta["model"], sha256=meta["sha256"],
                                    neighbors=rows), separators=(",", ":")), encoding="utf8")
    temp.replace(dest)
    publish_matrix(film.with_suffix(".similarity.bin"), ids, matrix, meta)
    print(dest, len(rows), rows[ids[0]][:3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "publish"])
    parser.add_argument("film", type=Path)
    parser.add_argument("folder", type=Path)
    run(**vars(parser.parse_args()))
