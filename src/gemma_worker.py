"""Encode synchronized stills, audio, ordered images and optional Spanish cues."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, EmbeddingGemma2Model


@torch.inference_mode()
def encode(rows, mode):
    prompts, images, sounds = [], [], []
    for r in rows:
        prompt = ""
        if mode not in ("audio","text"):
            ids = r["frames"] if mode in ("sequence","subtitles") else r["frames"][1:2]
            images.append([Image.open(folder/f"{i}.jpg").convert("RGB") for i in ids])
            prompt += processor.image_token*len(ids)
        if mode not in ("image","text"):
            start = round(16000*r["start"])
            wave = audio[start:start+64000]
            assert len(wave) == 64000
            sounds.append(wave.copy())
            prompt += processor.audio_token
        if mode in ("subtitles","text"):
            prompt += r["text"]
        prompts.append(prompt)
    batch = processor(text=prompts, images=images or None, audio=sounds or None,
                      padding=True,return_tensors="pt").to("cuda",dtype=torch.bfloat16)
    hidden = model(**batch).last_hidden_state.float()
    mean = (hidden*batch.attention_mask.unsqueeze(-1)).sum(1)/batch.attention_mask.sum(1,keepdim=True)
    vectors = torch.nn.functional.normalize(mean).cpu().numpy()
    assert vectors.shape == (len(rows),768) and np.allclose(np.linalg.norm(vectors,axis=1),1)
    return vectors


if __name__ == "__main__":
    folder = Path("data/representations/md_gemma2")
    root = Path("data/models/embeddinggemma-2")
    processor = AutoProcessor.from_pretrained(root,local_files_only=True)
    processor.image_processor.max_soft_tokens = 70
    model = EmbeddingGemma2Model.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16).to("cuda").eval()
    rows = json.loads((folder/"contexts.json").read_text())["rows"]
    audio = np.memmap(folder/"audio.raw",dtype="<f4",mode="r")
    for mode in ("audio","text","image","joint","sequence","subtitles"):
        selected = [i for i,r in enumerate(rows) if r["text"] or mode not in ("subtitles","text")]
        result = np.load(folder/"sequence.npy") if mode=="subtitles" else np.zeros((len(rows),768),np.float32)
        for j in range(0,len(selected),12):
            idx = selected[j:j+12]
            result[idx] = encode([rows[i] for i in idx], mode)
            if j%240 == 0:
                print(mode,j,len(idx),flush=True)
        np.save(folder/(mode+".npy"),result)
