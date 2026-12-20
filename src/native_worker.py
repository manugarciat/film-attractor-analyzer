"""Experimental native image + text features from local Qwen3.5-2B BF16."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import transformers
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import Qwen3_5Config, Qwen3_5Model, Qwen3_5Tokenizer


def load(root):
    path = root / "models/text_encoders/qwen3.5_2b_bf16.safetensors"
    folder = root / "comfy/text_encoders/qwen35_tokenizer"
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf8"))
    special = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf8"))["added_tokens_decoder"]
    merges = (folder / "merges.txt").read_text(encoding="utf8").splitlines()
    tokens = [v["content"] for v in special.values()]
    vocab.update({v["content"]: int(k) for k,v in special.items()})
    tokenizer = Qwen3_5Tokenizer(vocab=vocab, merges=[tuple(m.split()) for m in merges if m and not m.startswith("#version")])
    tokenizer.add_special_tokens({"additional_special_tokens":tokens})
    config = Qwen3_5Config(
        text_config=dict(vocab_size=248320, hidden_size=2048, intermediate_size=6144,
                         num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2,
                         head_dim=256, linear_num_key_heads=16, linear_num_value_heads=16,
                         linear_key_head_dim=128, linear_value_head_dim=128, rms_norm_eps=1e-6,
                         rope_parameters=dict(rope_type="default", rope_theta=1e7,
                                              mrope_section=[11, 11, 10], mrope_interleaved=True,
                                              partial_rotary_factor=.25)),
        vision_config=dict(depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16,
                           out_hidden_size=2048, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=2304,
                           hidden_act="gelu_pytorch_tanh"),
        image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
        vision_end_token_id=248054)
    with torch.device("cpu"):
        with init_empty_weights():
            model = Qwen3_5Model(config)
    weights = load_file(str(path))
    state = {k.removeprefix("model."): v for k,v in weights.items() if k.startswith("model.")}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to("cuda",torch.bfloat16), tokenizer, path


def pixels(path):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((320, 192), Image.Resampling.BICUBIC)
        rgb = np.asarray(im, dtype=np.float32)/127.5 - 1
    # Qwen packs 2x2 adjacent patches together and repeats a still twice.
    patches = torch.from_numpy(rgb).reshape(6,2,16,10,2,16,3).permute(0,3,1,4,6,2,5)
    return patches.unsqueeze(-3).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(240,-1)


@torch.inference_mode()
def run(folder, root):
    model, tokenizer, path = load(root)
    source = (folder / "inputs.json").read_bytes()
    rows = json.loads(source)
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)
    if ids("<|im_start|>") != [248045]:
        raise ValueError("Unexpected tokenizer")
    prefix = ids("<|im_start|>user\n") + [248053] + [248056]*60 + [248054]
    suffix = ids("\nRepresent this film moment in one word.<|im_end|>\n<|im_start|>assistant\n")
    results = []
    for i in range(0, len(rows), 8):
        batch = rows[i:i+8]
        image = torch.cat([pixels(row["path"]) for row in batch]).to("cuda", torch.bfloat16)
        sequences = [torch.tensor(prefix + ids("\n"+r["text"]) + suffix) for r in batch]
        inputs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=248044).cuda()
        lengths = torch.tensor([len(s) for s in sequences], device="cuda")
        mask = torch.arange(inputs.size(1), device="cuda")[None] < lengths[:,None]
        grid = torch.tensor([[1,12,20]]*len(batch), device="cuda")
        output = model(input_ids=inputs, attention_mask=mask.long(), use_cache=False,
                       pixel_values=image, image_grid_thw=grid, mm_token_type_ids=(inputs==248056).int())
        results.append(output.last_hidden_state[torch.arange(len(batch)),lengths-1].float().cpu().numpy())
        if i % 40 == 0:
            print(i+len(batch), flush=True)
    raw = np.concatenate(results)
    centered = raw - raw.mean(axis=0)
    matrix = centered / np.linalg.norm(centered, axis=1, keepdims=True)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid native output")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(model="Qwen3.5-2B BF16", sha256=sha, inputs_sha256=hashlib.sha256(source).hexdigest(),
                transformers=transformers.__version__, torch=torch.__version__,
                pooling="final token, film centering, L2", size=[320,192], prompt_ids=suffix)
    np.save(folder / "raw.npy", raw)
    np.save(folder / "vectors.npy", matrix)
    (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
    print(matrix.shape)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
