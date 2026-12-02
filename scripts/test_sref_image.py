"""Probe Lyra/Chameleon image-to-sref encoding against the loaded Krea 2 text encoder."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo

ROOT = Path(__file__).resolve().parent.parent
PICTURE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
           "relationships of the objects and background:<|im_end|>\n<|im_start|>user\nPicture 1: "
           "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n")


def main():
    pipe = load_krea2_turbo()
    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct", cache_dir="/home/user/hf_cache")
    image = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB").resize((256, 384), Image.Resampling.LANCZOS)
    inputs = processor(text=[PICTURE], images=[image], return_tensors="pt")
    print("keys:", list(inputs.keys()))
    print("input_ids shape:", inputs["input_ids"].shape, "grid:", inputs.get("image_grid_thw"))
    ids = inputs["input_ids"][0].tolist()
    tok = processor.tokenizer
    print("image_pad id:", tok.convert_tokens_to_ids("<|image_pad|>"), "count:", ids.count(tok.convert_tokens_to_ids("<|image_pad|>")))
    print("vision_start positions:", [i for i, t in enumerate(ids) if t == tok.convert_tokens_to_ids("<|vision_start|>")])
    print("vision_end positions:", [i for i, t in enumerate(ids) if t == tok.convert_tokens_to_ids("<|vision_end|>")])
    print("first 45 tokens:", tok.convert_ids_to_tokens(ids[:45]))
    print("last 12 tokens:", tok.convert_ids_to_tokens(ids[-12:]))
    inputs = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = pipe.text_encoder(**inputs, output_hidden_states=True)
        h = torch.stack([outputs.hidden_states[i] for i in [2,5,8,11,14,17,20,23,26,29,32,35]], dim=2)
        print("stacked hidden shape:", h.shape)
        for start in [0, 34, h.shape[1]-108]:
            hh = h[:, start:start+108]
            if hh.shape[1] != 108:
                continue
            fused = pipe.transformer.txt_in(pipe.transformer.text_fusion(hh, attention_mask=None))
            print("start", start, "fused shape", fused.shape, "norm", fused.float().norm().item())
            enc = np.load("/home/user/hf_cache/models--tensorkelechi--krea2-style-adapter-fix/snapshots/aea3f1669c2427ea35f6c55f2c5e09cf156c187a/sref_image_clean.npz")
            encode = torch.from_numpy(enc["encode"].astype(np.float32)).reshape(64, -1).cuda()
            z = (encode @ fused[0].float().reshape(-1)).cpu().numpy() - enc["bias"]
            print("z stats", z[:8], "norm", np.linalg.norm(z))


if __name__ == "__main__":
    main()
