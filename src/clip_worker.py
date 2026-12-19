"""Offline CLIP ViT-H/14 worker. Run in a separate torch environment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(folder, weights, batch):
    with (folder / "frames.csv").open(encoding="utf8", newline="") as f:
        frames = list(csv.DictReader(f))
    config = dict(hidden_act="gelu", hidden_size=1280, image_size=224,
                  intermediate_size=5120, num_attention_heads=16,
                  num_hidden_layers=32, patch_size=14, projection_dim=1024)
    with torch.device("meta"):
        model = CLIPVisionModelWithProjection(CLIPVisionConfig(**config))
    state = load_file(str(weights))
    state.pop("vision_model.embeddings.position_ids", None)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    emb = model.vision_model.embeddings
    emb.position_ids = torch.arange(257).unsqueeze(0)
    model = model.eval().to("cuda",dtype=torch.float16)
    mean = np.array([.48145466,.4578275,.40821073],dtype=np.float32)
    std = np.array([.26862954,.26130258,.27577711],dtype=np.float32)
    vectors, inputs = [], []
    with torch.inference_mode():
        for i in range(0,len(frames),batch):
            images = []
            for row in frames[i:i+batch]:
                path = Path(row["keyframe_path"])
                inputs.append([int(row["shot_number"]),sha(path)])
                with Image.open(path) as im:
                    crop = ImageOps.fit(im.convert("RGB"),(224,224),Image.Resampling.BICUBIC)
                    images.append((np.asarray(crop,dtype=np.float32)/255-mean)/std)
            pixels = torch.from_numpy(np.stack(images)).permute(0,3,1,2).to("cuda",torch.float16)
            output = model(pixel_values=pixels).image_embeds.float()
            vectors.append(torch.nn.functional.normalize(output).cpu().numpy())
            if i % (batch*10)==0:
                print(i+len(images),flush=True)
    matrix = np.concatenate(vectors)
    if not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5):
        raise ValueError("Invalid output norms")
    manifest = dict(model=weights.name, sha256=sha(weights), config=config, inputs=inputs,
                    preprocessing="RGB center crop 224 bicubic", mean=mean.tolist(), std=std.tolist(),
                    torch=torch.__version__, transformers=transformers.__version__, dtype="fp16", batch=batch)
    with (folder/"vectors.npy").open("xb") as f:
        np.save(f,matrix)
    with (folder/"manifest.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f)
    print(matrix.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("--batch",type=int,default=24)
    encode(**vars(parser.parse_args()))
