"""Local inference with V-JEPA 2 ViT-L and temporal controls."""
from pathlib import Path
import json
import numpy as np
import torch
from transformers import VJEPA2Model


@torch.inference_mode()
def encode(frames):
    chunks = []
    for i in range(0,len(frames),8):
        x = torch.tensor(frames[i:i+8], device="cuda").permute(0,1,4,2,3).float()/255
        x = ((x-mean)/std).to(torch.bfloat16)
        y = model(pixel_values_videos=x,skip_predictor=True).last_hidden_state
        chunks.append(torch.nn.functional.normalize(y.float().mean(1)).cpu().numpy())
        if i%160 == 0:
            print(i,len(frames),flush=True)
    return np.vstack(chunks)


if __name__ == "__main__":
    folder = Path("data/representations/md_jepa")
    root = Path("data/models/vjepa2-vitl-fpc64-256")
    cfg = json.loads((root/"video_preprocessor_config.json").read_text())
    mean,std = [torch.tensor(cfg[k],device="cuda").view(1,1,3,1,1) for k in ("image_mean","image_std")]
    model = VJEPA2Model.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16).to("cuda").eval()
    frames = np.load(folder/"frames.npy",mmap_mode="r")
    rows = json.loads((folder/"contexts.json").read_text())["rows"]
    rng = np.random.default_rng(42)
    ids = np.concatenate([rng.choice([i for i,r in enumerate(rows) if r["inside"]==v],64,replace=False)
                          for v in (True,False)])
    subset = frames[ids]
    forward = encode(subset)
    reverse = encode(subset[:,::-1].copy())
    random = encode(np.stack([rng.permutation(x) for x in subset]))
    np.savez(folder/"controls.npz",ids=ids,forward=forward,reverse=reverse,random=random)
    for other in (reverse,random,np.roll(forward,1,axis=0)):
        print(np.median((forward*other).sum(1).reshape(2,64),axis=1),flush=True)
    vectors = encode(frames)
    assert vectors.shape == (len(rows),1024) and np.allclose(np.linalg.norm(vectors,axis=1),1)
    np.save(folder/"vectors.npy",vectors)
