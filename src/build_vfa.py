"""Build VFA's merged LLaVA-OneVision-1.5-8B, so it can be evaluated like any other backbone.

VFA (Li et al., ACL 2026, github.com/sustech-nlp/VFA) adds multilingual
ability to an MLLM without images. It fine-tunes the MLLM's base LLM
(Qwen3-8B-Base) on 100K multilingual text instructions, then merges that
fine-tune into the MLLM's language model. The authors released the
fine-tuned LLM (ModelScope YQ0509/MMLM-via-Model-Merge), but not the
merged MLLM, so we rebuild it here.

The merge copies their scripts/merge/vlm_model_merge.py and merge_utils.ties:
- Every language-model weight is merged, except embed_tokens and lm_head,
  which keep LLaVA-OV's values. The vision tower is untouched.
- Two task vectors, both measured from Qwen3-8B-Base:
      tv_vlm = LLaVA-OV - base,   tv_llm = fine-tune - base
- TIES: keep the top `density` fraction of each task vector by magnitude,
  elect each weight's sign from the sum of the two, then average the
  entries that agree with that sign, each scaled by alpha.
      merged = base + that average
Their paper picks TIES with alpha 1.0 for LLaVA-OV-1.5-8B (Table 13). It
does not state the density; 0.2 is their script's default.

We work on the safetensors files directly. Their script loads the model
with LLaVA-OV's remote code, which does not run under transformers 5 (see
rice_vit.py). The raw checkpoint names its language model "model.*",
the same as Qwen3ForCausalLM, so keys line up one to one.

Usage (one GPU makes the top-k fast; CPU also works):
    python -m src.build_vfa --finetuned $SCRATCH/M2-ALIGN/models/vfa_qwen3-8b-base-multilingual-sft
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from src.backbones import HF_CACHE, MODELS_DIR

VLM = "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"
BASE = "Qwen/Qwen3-8B-Base"
ALPHA = 1.0
DENSITY = 0.2


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge VFA's multilingual fine-tune into LLaVA-OV-1.5-8B.")
    parser.add_argument("--finetuned", required=True, help="Folder with VFA's fine-tuned Qwen3-8B-Base (safetensors).")
    parser.add_argument("--out", default=os.path.join(MODELS_DIR, "llava-ov-8b-vfa"))
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--density", type=float, default=DENSITY)
    args = parser.parse_args()
    build(args)


def build(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vlm_dir = snapshot_download(VLM, cache_dir=HF_CACHE)
    base = TensorFolder(snapshot_download(BASE, cache_dir=HF_CACHE))
    finetuned = TensorFolder(args.finetuned)
    os.makedirs(args.out, exist_ok=True)

    merged_keys = []
    for shard in sorted(glob.glob(os.path.join(vlm_dir, "*.safetensors"))):
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
                if is_merged(key):
                    vlm_w = tensors[key].to(device, torch.float32)
                    base_w = base.get(key).to(device, torch.float32)
                    llm_w = finetuned.get(key).to(device, torch.float32)
                    merged = base_w + ties([vlm_w - base_w, llm_w - base_w], args.alpha, args.density)
                    tensors[key] = merged.to(tensors[key].dtype).cpu()
                    merged_keys.append(key)
        save_file(tensors, os.path.join(args.out, os.path.basename(shard)), metadata={"format": "pt"})
        print(f"wrote {os.path.basename(shard)}", flush=True)

    # Everything else (configs, tokenizer, processor, chat template) is LLaVA-OV's.
    for path in glob.glob(os.path.join(vlm_dir, "*")):
        if os.path.isfile(path) and not path.endswith(".safetensors"):
            shutil.copy(path, args.out)
    with open(os.path.join(args.out, "vfa_merge.json"), "w") as f:
        json.dump({"vlm": VLM, "base": BASE, "finetuned": args.finetuned, "method": "ties",
                   "alpha": args.alpha, "density": args.density, "n_merged_tensors": len(merged_keys)}, f, indent=2)
    print(f"merged {len(merged_keys)} tensors -> {args.out}")


def is_merged(key: str) -> bool:
    """Language-model weights, except the token embeddings and the output head (as in VFA)."""
    return key.startswith("model.") and "embed_tokens" not in key


class TensorFolder:
    """Read single tensors by name from a folder of safetensors shards."""

    def __init__(self, folder: str) -> None:
        with open(os.path.join(folder, "model.safetensors.index.json")) as f:
            self.shard_of = json.load(f)["weight_map"]
        self.folder = folder

    def get(self, key: str) -> torch.Tensor:
        with safe_open(os.path.join(self.folder, self.shard_of[key]), framework="pt") as f:
            return f.get_tensor(key)


def ties(task_vectors: list[torch.Tensor], alpha: float, density: float) -> torch.Tensor:
    """merge_utils.ties from VFA, with both task vectors weighted by alpha."""
    pruned = torch.stack([keep_top(tv, density) for tv in task_vectors])
    # Elect sign: the sign of the summed (pruned, unweighted) task vectors. Ties go positive.
    majority = torch.where(pruned.sum(dim=0) >= 0, 1.0, -1.0)
    agrees = pruned.sign() == majority  # pruned-away zeros never agree
    weighted = pruned * alpha
    return (weighted * agrees).sum(dim=0) / agrees.sum(dim=0).clamp(min=1)


def keep_top(tensor: torch.Tensor, density: float) -> torch.Tensor:
    """Zero all but the `density` fraction of entries with the largest magnitude."""
    if density >= 1:
        return tensor
    k = int(density * tensor.numel())
    mask = torch.zeros(tensor.numel(), device=tensor.device)
    mask[tensor.abs().reshape(-1).topk(k).indices] = 1
    return tensor * mask.reshape(tensor.shape)


if __name__ == "__main__":
    main()
