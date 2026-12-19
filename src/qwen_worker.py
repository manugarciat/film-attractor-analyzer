"""Offline adapter for Ollama's Qwen3 Embedding 0.6B GGUF and Transformers 5."""
import hashlib
import json
from pathlib import Path
import sys

import gguf
import numpy as np
import torch
import transformers
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3Model


def load(path):
    reader = gguf.GGUFReader(str(path))
    fields = reader.fields
    if fields["general.name"].contents() != "Qwen3 Embedding 0.6b":
        raise ValueError("Expected Qwen3 Embedding 0.6b")
    tokens = fields["tokenizer.ggml.tokens"].contents()
    merges = fields["tokenizer.ggml.merges"].contents()
    tokenizer = Qwen2Tokenizer(vocab={v: i for i, v in enumerate(tokens)},
                                merges=[tuple(m.split(" ")) for m in merges])
    config = Qwen3Config(vocab_size=len(tokens), hidden_size=1024, intermediate_size=3072,
                         num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                         head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=32768,
                         rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    model = Qwen3Model(config).eval()
    keys = dict(attn_k="self_attn.k_proj", attn_q="self_attn.q_proj", attn_v="self_attn.v_proj",
                attn_output="self_attn.o_proj", attn_k_norm="self_attn.k_norm",
                attn_q_norm="self_attn.q_norm", attn_norm="input_layernorm",
                ffn_norm="post_attention_layernorm", ffn_down="mlp.down_proj",
                ffn_gate="mlp.gate_proj", ffn_up="mlp.up_proj")
    state = {}
    for t in reader.tensors:
        if t.name.startswith("blk."):
            _, layer, part, _ = t.name.split(".")
            name = f"layers.{layer}.{keys[part]}.weight"
        else:
            name = {"output_norm.weight": "norm.weight",
                    "token_embd.weight": "embed_tokens.weight"}[t.name]
        state[name] = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
    model.load_state_dict(state, strict=True)
    return tokenizer, model.to("cuda", torch.bfloat16), fields["tokenizer.ggml.eos_token_id"].contents()


@torch.inference_mode()
def encode(folder):
    root = Path.home() / ".ollama/models"
    manifest = root / "manifests/registry.ollama.ai/library/qwen3-embedding/0.6b"
    digest = json.loads(manifest.read_text())["layers"][0]["digest"].split(":")[1]
    path = root / "blobs" / ("sha256-" + digest)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Model checksum mismatch")
    tokenizer, model, eos = load(path)
    source = (folder / "windows.json").read_bytes()
    windows = json.loads(source)
    vectors = []
    for start in range(0, len(windows), 24):
        batch = windows[start:start + 24]
        ids = [tokenizer.encode(w["text"], add_special_tokens=False) + [eos] for w in batch]
        lengths = torch.tensor(list(map(len, ids)), device="cuda")
        padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids],
                                                  batch_first=True, padding_value=eos).cuda()
        mask = torch.arange(padded.shape[1], device="cuda")[None] < lengths[:, None]
        hidden = model(input_ids=padded, attention_mask=mask.long(), use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(ids)), lengths - 1].float()
        vectors.append(torch.nn.functional.normalize(last).cpu().numpy())
    matrix = np.concatenate(vectors)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid norms")
    np.save(folder / "vectors.npy", matrix)
    meta = dict(model="qwen3-embedding:0.6b", sha256=digest, pooling="last EOS",
                inputs_sha256=hashlib.sha256(source).hexdigest(), precision="bf16",
                torch=torch.__version__, transformers=transformers.__version__)
    (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
    print(matrix.shape)


if __name__ == "__main__":
    encode(Path(sys.argv[1]))
