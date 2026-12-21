"""The frozen vision-language model (the "backbone") that the mapping feeds into.

The backbone never trains. model.py builds its input as one sequence of
embeddings. The sequence mixes three things: the backbone's own token
embeddings, its image features, and the mapping's output. This file wraps
those pieces as LLMInputs, runs the backbone on them, and returns a loss,
logits or generated text.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import json
import os
from dataclasses import dataclass, replace

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Gemma3ForConditionalGeneration,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3VLForConditionalGeneration,
)

from src.rice_vit import RiceViT

HF_CACHE = os.path.join(os.environ.get("SCRATCH", "."), "huggingface", "hub")
MODELS_DIR = os.path.join(os.environ.get("SCRATCH", "."), "M2-ALIGN", "models")
# Qwen3-VL and LLaVA-OneVision-1.5 resize every image to exactly this many pixels.
# Gemma 3 always uses 896x896. At 32x32 px per merged visual token, 256*256 is 64
# tokens, against roughly 1,400 for the processor's own default on a CVQA photograph.
#
# The budget is not neutral on CVQA. Scoring one checkpoint on identical items at
# 588 merged tokens instead of 64 is worth +3.35 accuracy points averaged over
# bn/ga/jv/mn/si (35.26 -> 38.61), and it changes the sign of the comparison
# against the zero-shot backbone: below its backbone at 64 tokens, above it at
# 588. On xGQA the same sweep is flat (+0.11, p = 0.17), so this is
# benchmark-dependent rather than a general "use more pixels" -- the curve is
# steep below roughly 187 merged tokens and flat above.
#
# Overridable so the budget can be swept without editing the source; the default
# is unchanged, so every number produced before this reproduces exactly.
VISUAL_PIXELS = int(os.environ.get("VISUAL_PIXELS", 256 * 256))

BACKBONES = {
    "qwen-2b": ("qwen3vl", "Qwen/Qwen3-VL-2B-Instruct"),
    "qwen-8b": ("qwen3vl", "Qwen/Qwen3-VL-8B-Instruct"),
    "qwen-32b": ("qwen3vl", "Qwen/Qwen3-VL-32B-Instruct"),
    "gemma-12b": ("gemma3", "google/gemma-3-12b-it"),
    "llava-ov-8b": ("llava-ov-1.5", "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"),
    # Comparison models. Direct evaluation only: they cannot train a mapping.
    "pangea-7b": ("eval-only", "neulab/Pangea-7B-hf"),
    "aya-vision-8b": ("eval-only", "CohereLabs/aya-vision-8b"),
    # LLaVA-OV-1.5-8B with VFA's multilingual text task vector merged in. Built by src/build_vfa.py.
    "llava-ov-8b-vfa": ("llava-ov-1.5", os.path.join(MODELS_DIR, "llava-ov-8b-vfa")),
}


@dataclass
class LLMInputs:
    """One batch of input embeddings, plus the extra tensors Qwen3-VL needs.

    Each row is one example, stored as one embedding per position.
    - mask: 1 for a real token, 0 for padding.
    - token_types: 1 for an image token, 0 for a text token. Qwen3-VL uses
      this to give image tokens 2D positions.
    - image_grid: each image's size in patches (time, height, width).
    - deepstack: extra image features taken from earlier vision layers.
      Qwen3-VL adds them into its first few decoder layers.
    - positions: the position of every token. _call fills this in.
    image_grid and deepstack are None when the batch has no image.
    """

    embeds: torch.Tensor  # [B, S, D]
    mask: torch.Tensor  # [B, S]
    token_types: torch.Tensor  # [B, S]
    image_grid: torch.Tensor | None = None  # [B, 3]
    deepstack: list[torch.Tensor] | None = None  # one per layer, [n_image_tokens, D]
    positions: torch.Tensor | None = None  # [3, B, S]

    @staticmethod
    def cat(parts: list[LLMInputs]) -> LLMInputs:
        """Join pieces end to end. Only one piece may hold the image.

        A batch has one image_grid and one deepstack, so they can only
        describe one image block per row.
        """
        with_image = [p for p in parts if p.image_grid is not None]
        if len(with_image) > 1:
            raise ValueError("Only one part of the sequence can carry images.")
        image = with_image[0] if with_image else None
        return LLMInputs(
            embeds=torch.cat([p.embeds for p in parts], dim=1),
            mask=torch.cat([p.mask for p in parts], dim=1),
            token_types=torch.cat([p.token_types for p in parts], dim=1),
            image_grid=image.image_grid if image else None,
            deepstack=image.deepstack if image else None,
        )


def squeeze_pad(inputs: LLMInputs, labels: torch.Tensor | None = None) -> tuple[LLMInputs, torch.Tensor | None]:
    """Move each row's padding to the left, then drop columns that are all padding.

    model.py pads each piece of the sequence on its own. So padding can sit
    in the middle of a row, like [prefix, pad, pad, chat]. This turns it into
    [pad, pad, prefix, chat]. generate() needs this, because it appends new
    tokens on the right.

    Real tokens keep their order. That matters for images: deepstack lists
    image features in order, and they must still line up with the image
    tokens. labels and positions are moved the same way as the embeddings.
    """
    is_real = inputs.mask != 0
    # Padding gets key 0. Real tokens get their position: 1, 2, 3, ...
    # Sorting by this key puts padding first and keeps real tokens in order.
    sort_key = is_real.long() * torch.arange(1, is_real.size(1) + 1, device=is_real.device)
    new_order = sort_key.argsort(dim=1)
    # Keep a column if at least one row has a real token there.
    keep = is_real.gather(1, new_order).any(dim=0)

    # positions is [3, B, S]. Put the batch first so it moves like the rest.
    # Backbones with plain 1D positions leave it as None.
    positions = None
    if inputs.positions is not None:
        positions = _reorder_columns(inputs.positions.permute(1, 2, 0), new_order, keep).permute(2, 0, 1)
    squeezed = replace(
        inputs,
        embeds=_reorder_columns(inputs.embeds, new_order, keep),
        mask=_reorder_columns(inputs.mask, new_order, keep),
        token_types=_reorder_columns(inputs.token_types, new_order, keep),
        positions=positions,
    )
    if labels is not None:
        labels = _reorder_columns(labels, new_order, keep)
    return squeezed, labels


def _reorder_columns(t: torch.Tensor, new_order: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Rearrange the columns of t ([B, S, ...]) into new_order, then keep only the kept columns."""
    extra_dims = (1,) * (t.dim() - 2)
    index = new_order.reshape(*new_order.shape, *extra_dims).expand_as(t)
    return t.gather(1, index)[:, keep]


def pad_images(features: torch.Tensor, n_tokens: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Split image tokens stacked end to end ([total, D]) into one padded row per image.

    Returns embeds [n_images, longest, D] and mask [n_images, longest].
    """
    longest = max(n_tokens)
    embeds = features.new_zeros(len(n_tokens), longest, features.size(-1))
    mask = torch.zeros(len(n_tokens), longest, dtype=torch.long, device=features.device)
    for i, image_tokens in enumerate(features.split(n_tokens)):
        embeds[i, :len(image_tokens)] = image_tokens
        mask[i, :len(image_tokens)] = 1
    return embeds, mask


@contextlib.contextmanager
def _deepstack_injection(text_model: nn.Module, inputs: LLMInputs):
    """Hand the DeepStack features to the decoder on its first call only.

    Qwen3-VL adds DeepStack features into its first decoder layers. But it
    only does this when it runs the vision tower itself, from pixel_values.
    We run the vision tower ourselves and pass ready-made embeddings
    instead, so Qwen3-VL never sees the features. This hook adds them back
    as arguments to the decoder.

    Only the first call gets them. In training, that is the only call. In
    generation, the first call reads the whole prompt, including the image.
    Each later call reads just one new text token, so there is no image to
    add features to.
    """
    if inputs.deepstack is None:
        yield
        return

    pending = {
        "visual_pos_masks": (inputs.token_types == 1) & (inputs.mask != 0),
        "deepstack_visual_embeds": inputs.deepstack,
    }
    hook = text_model.register_forward_pre_hook(functools.partial(_add_deepstack_once, pending), with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()


def _add_deepstack_once(pending: dict, module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Copy the DeepStack arguments into this call, then empty pending so later calls run unchanged."""
    kwargs.update(pending)
    pending.clear()
    return args, kwargs


class VLMBackbone(nn.Module):
    """A frozen vision-language model and its processor.

    This class holds the parts that work the same for any model. A subclass
    loads self.model and self.processor, and fills in the model-specific
    methods: embed_vision, merge_vision and _call.

    self.model must be the module that owns the token embeddings and
    generate(). train.py turns on gradient checkpointing through it.
    """

    model: nn.Module
    processor = None
    # Extra processor arguments for images, such as the resize target.
    image_kwargs: dict = {}
    # The image processing the model's own paper evaluated with (evaluate.py
    # --images reference). Empty means the processor's defaults.
    reference_image_kwargs: dict = {}
    # How many tokens one image adds to a chat. render_chat adds this to
    # max_len, so max_len only limits the text.
    image_tokens: int = 0
    # The backbone multiplies its own token embeddings by this. Embeddings
    # passed in directly skip that step, so text_part applies it to the
    # mapping's output. The mapping then works at the scale of the raw
    # embedding table on every backbone.
    embed_scale: float = 1.0
    # Training stages that recompute activations in the backward pass to save memory.
    checkpoint_stages: set = {3}

    def freeze(self) -> None:
        """Freeze every weight the backbone holds, including a separate vision tower."""
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def dim(self) -> int:
        return self.model.get_input_embeddings().embedding_dim

    @property
    def dtype(self) -> torch.dtype:
        return self.model.get_input_embeddings().weight.dtype

    @property
    def device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    @property
    def bos_id(self) -> int:
        """The token that starts the mapped prefix. Qwen has no BOS token, so it uses PAD."""
        return self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.pad_token_id

    @property
    def end_id(self) -> int:
        """The token that ends an assistant reply. Training targets end with it, and generate stops at it."""
        return self.tokenizer.eos_token_id

    def embed_tokens(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> LLMInputs:
        """Look up the backbone's embeddings for token ids. All positions are marked as text."""
        mask = torch.ones_like(ids) if mask is None else mask
        embeds = self.model.get_input_embeddings()(ids).to(self.dtype)
        return LLMInputs(embeds, mask, torch.zeros_like(ids))

    def text_part(self, embeds: torch.Tensor, mask: torch.Tensor) -> LLMInputs:
        """Wrap the mapping's output as LLMInputs. The backbone treats it as text."""
        return LLMInputs((embeds * self.embed_scale).to(self.dtype), mask, torch.zeros_like(mask))

    def render_chat(self, messages: list[dict], image: Image.Image | None = None, max_len: int | None = None) -> dict:
        """Turn a chat into token ids. The ids end where the assistant's reply would start.

        Each message's content is a plain string. If an image is given, it
        goes before the text of the last message. The processor then adds
        image placeholder tokens and computes pixel_values. merge_vision
        later fills those placeholders with image features.
        Returns CPU tensors for a batch of one. The image-token mask is
        always called mm_token_type_ids, whatever the processor calls it.
        """
        if max_len and image is not None:
            max_len += self.image_tokens
        truncation = {"truncation": True, "max_length": max_len} if max_len else {}
        if image is None and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                **truncation,
            )

        # The processor wants content as a list of typed parts, so the image can be one of them.
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        if image is not None:
            parts[-1]["content"].insert(0, {"type": "image", "image": image})
        chat = self.processor.apply_chat_template(
            parts, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            processor_kwargs={**self.image_kwargs, **truncation},
        )
        if "token_type_ids" in chat:
            chat["mm_token_type_ids"] = chat.pop("token_type_ids")
        return chat

    def batch_chats(self, chats: list[dict]) -> dict:
        """Combine chats from render_chat into one batch.

        Shorter chats get padding on the right. Image tensors are joined
        end to end, because the backbones keep all images of a batch in one tensor.
        """
        n = len(chats)
        longest = max(c["input_ids"].size(1) for c in chats)
        batch = {
            "input_ids": torch.full((n, longest), self.tokenizer.pad_token_id, dtype=torch.long),
            "attention_mask": torch.zeros((n, longest), dtype=torch.long),
            "mm_token_type_ids": torch.zeros((n, longest), dtype=torch.long),
        }
        for i, c in enumerate(chats):
            length = c["input_ids"].size(1)
            for key in batch:
                if key in c:
                    batch[key][i, :length] = c[key][0]
        for key in ("pixel_values", "image_grid_thw", "image_sizes"):
            if any(key in c for c in chats):
                batch[key] = torch.cat([c[key] for c in chats if key in c], dim=0)
        return batch

    def without_bos(self, chat: dict) -> dict:
        """Drop the chat's leading BOS, for a chat that follows the mapped prefix.

        The prefix already starts with BOS, and a second BOS in the middle
        of the sequence confuses models that have one (Gemma). Qwen has no
        BOS, so its chats pass through unchanged. Rows with an empty chat
        are all padding, so dropping their first column loses nothing.
        """
        bos = self.tokenizer.bos_token_id
        first = chat["input_ids"][:, 0]
        if bos is None or not (first == bos).any():
            return chat
        if not ((first == bos) | (chat["attention_mask"][:, 0] == 0)).all():
            raise ValueError("Some chats in the batch start with BOS and some do not.")
        per_token = ("input_ids", "attention_mask", "mm_token_type_ids")
        return {key: t[:, 1:] if key in per_token else t for key, t in chat.items()}

    def process_images(self, images: list[Image.Image]) -> dict:
        """Stage 2: turn images into pixel_values (and image_grid_thw for Qwen-style models), outside any chat.

        Every image is resized the same way, so all images in a batch get
        the same number of image tokens.
        """
        out = self.processor.image_processor(images=images, return_tensors="pt", **self.image_kwargs)
        return {key: out[key] for key in ("pixel_values", "image_grid_thw") if key in out}

    def embed_vision(self, image: dict) -> LLMInputs:
        """Stage 2: embed each image of process_images' output as its own block, outside any chat."""
        raise NotImplementedError

    def merge_vision(self, chat: dict) -> LLMInputs:
        """Stage 3 and evaluation: embed a chat and put the image features into its placeholders."""
        raise NotImplementedError

    def _call(self, inputs: LLMInputs, **kwargs):
        """Run the backbone. kwargs go to forward(), or to generate() when generate=True."""
        raise NotImplementedError

    def loss(self, inputs: LLMInputs, labels: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy on the target tokens in labels, placed right after inputs.

        Only the target tokens are scored. The inputs and the padding get
        label -100, which the loss skips.
        """
        target = self.embed_tokens(labels["input_ids"], labels["attention_mask"])
        full = LLMInputs.cat([inputs, target])
        label_ids = labels["input_ids"].masked_fill(labels["attention_mask"] == 0, -100)
        label_ids = torch.cat([torch.full_like(inputs.mask, -100), label_ids], dim=1)
        return self._call(full, labels=label_ids).loss

    def logits(self, inputs: LLMInputs) -> torch.Tensor:
        return self._call(inputs).logits

    def generate(self, inputs: LLMInputs, max_new_tokens: int, **kwargs) -> list[str]:
        """Greedy decoding. Returns one answer string per row."""
        ids = self._call(
            inputs, generate=True, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.end_id, **kwargs,
        )
        # We pass embeddings, not token ids, so generate() returns only the new tokens.
        # There is no prompt to cut off.
        texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [t.strip() for t in texts]


class Qwen3VLBackbone(VLMBackbone):
    image_kwargs = {"min_pixels": VISUAL_PIXELS, "max_pixels": VISUAL_PIXELS}
    # One token per 32x32 pixels: 16x16 patches, merged 2x2.
    image_tokens = VISUAL_PIXELS // 32**2

    def __init__(self, model_id: str) -> None:
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=HF_CACHE)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, cache_dir=HF_CACHE, dtype="auto")
        self.freeze()

    def _image_features(self, pixel_values: torch.Tensor, image_grid: torch.Tensor):
        """Run the vision tower.

        Returns three things: the image tokens of all images stacked into
        one tensor, the DeepStack features, and how many tokens each image has.
        """
        out = self.model.model.get_image_features(pixel_values, image_grid, return_dict=True)
        features = torch.cat(out.pooler_output, dim=0).to(self.dtype)
        deepstack = []
        for layer in out.deepstack_features:
            # Newer Transformers splits each layer's visual tokens by image.
            if isinstance(layer, (tuple, list)):
                layer = torch.cat(layer, dim=0)
            deepstack.append(layer.to(self.dtype))
        n_tokens = [len(f) for f in out.pooler_output]
        return features, deepstack, n_tokens

    def embed_vision(self, image: dict) -> LLMInputs:
        """Each row becomes <|vision_start|>, the image tokens, then <|vision_end|>.

        The rows are padded to the same length. model.py puts this block
        next to the mapped caption.
        """
        image_grid = image["image_grid_thw"]
        features, deepstack, n_tokens = self._image_features(image["pixel_values"], image_grid)
        embeds, mask = pad_images(features, n_tokens)
        config = self.model.config
        start = self.embed_tokens(torch.full((len(n_tokens), 1), config.vision_start_token_id, device=features.device))
        end = self.embed_tokens(torch.full((len(n_tokens), 1), config.vision_end_token_id, device=features.device))
        block = LLMInputs(embeds, mask, torch.ones_like(mask), image_grid=image_grid, deepstack=deepstack)
        return LLMInputs.cat([start, block, end])

    def merge_vision(self, chat: dict) -> LLMInputs:
        inputs = self.embed_tokens(chat["input_ids"], chat["attention_mask"])
        if "pixel_values" not in chat:
            return inputs

        features, deepstack, _ = self._image_features(chat["pixel_values"], chat["image_grid_thw"])
        # placeholders is True wherever the chat holds an image placeholder token.
        placeholders, _ = self.model.model.get_placeholder_mask(
            chat["input_ids"], inputs_embeds=inputs.embeds, image_features=features,
        )
        inputs.embeds = inputs.embeds.masked_scatter(placeholders, features)
        inputs.token_types = chat["mm_token_type_ids"]
        inputs.image_grid = chat["image_grid_thw"]
        inputs.deepstack = deepstack
        return inputs

    def _rope_positions(self, inputs: LLMInputs) -> torch.Tensor:
        """Compute Qwen3-VL's 3D token positions (M-RoPE).

        Text tokens count up in a line. Image tokens get a (time, row,
        column) position, so the model knows where each patch sits in the
        image. Qwen3-VL normally works these out from input_ids. We pass
        embeddings instead, and without this every token would get a plain
        1D position. get_rope_index only reads the token types and the mask,
        so zeros work as input_ids.
        """
        positions, _ = self.model.model.get_rope_index(
            input_ids=torch.zeros_like(inputs.token_types),
            mm_token_type_ids=inputs.token_types,
            image_grid_thw=inputs.image_grid,
            attention_mask=inputs.mask,
        )
        return positions

    def _call(self, inputs: LLMInputs, labels: torch.Tensor | None = None, generate: bool = False, **kwargs):
        # Positions come first. get_rope_index uses the mask to skip padding,
        # so padding in the middle of a row is fine here. squeeze_pad then
        # moves the padding to the left, and the positions move with it.
        inputs = replace(inputs, positions=self._rope_positions(inputs))
        inputs, labels = squeeze_pad(inputs, labels)
        if labels is not None:
            kwargs["labels"] = labels
        run = self.model.generate if generate else self.model
        with _deepstack_injection(self.model.model.language_model, inputs):
            return run(inputs_embeds=inputs.embeds, attention_mask=inputs.mask, position_ids=inputs.positions, **kwargs)


class Gemma3Backbone(VLMBackbone):
    """Gemma 3: a SigLIP vision tower and a Gemma 3 language model, natively in transformers.

    How it differs from Qwen3-VL:
    - Every image is 896x896 and becomes 256 tokens.
    - Positions are plain 1D, so nothing is passed for them. After
      squeeze_pad each row's real tokens sit side by side, and RoPE only
      sees distances between tokens, so a row's left padding changes nothing.
    - Image tokens attend to each other in both directions. Gemma builds
      that mask from token_type_ids, which _call passes on.
    - It has a BOS token, so chats after the mapped prefix drop theirs (see without_bos).
    - It scales its token embeddings by sqrt(hidden size) (see embed_scale).
    - A reply ends with <end_of_turn>, not with the tokenizer's EOS.
    """

    image_tokens = 256 + 8  # the image tokens, plus <start_of_image>, <end_of_image> and the blank lines around them
    # Stage 2 (4 images of 256 tokens, 512-token captions) peaks at 38 GB on a 40 GB A100 without this.
    checkpoint_stages = {2, 3}

    def __init__(self, model_id: str) -> None:
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=HF_CACHE)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(model_id, cache_dir=HF_CACHE, dtype="auto")
        self.embed_scale = self.model.config.text_config.hidden_size**0.5
        self.freeze()

    @property
    def end_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids("<end_of_turn>")

    def _image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """The image tokens of each image: [n_images, 256, D]."""
        out = self.model.model.get_image_features(pixel_values.to(self.dtype), return_dict=True)
        return out.pooler_output.to(self.dtype)

    def embed_vision(self, image: dict) -> LLMInputs:
        """Each row becomes <start_of_image>, the 256 image tokens, then <end_of_image>."""
        features = self._image_features(image["pixel_values"])
        n_images, n_tokens, _ = features.shape
        device = features.device
        start = self.embed_tokens(torch.full((n_images, 1), self.tokenizer.convert_tokens_to_ids(self.tokenizer.boi_token), device=device))
        end = self.embed_tokens(torch.full((n_images, 1), self.tokenizer.convert_tokens_to_ids(self.tokenizer.eoi_token), device=device))
        mask = torch.ones(n_images, n_tokens, dtype=torch.long, device=device)
        return LLMInputs.cat([start, LLMInputs(features, mask, torch.ones_like(mask)), end])

    def merge_vision(self, chat: dict) -> LLMInputs:
        inputs = self.embed_tokens(chat["input_ids"], chat["attention_mask"])
        if "pixel_values" not in chat:
            return inputs
        features = self._image_features(chat["pixel_values"])
        placeholders = self.model.model.get_placeholder_mask(
            chat["input_ids"], inputs_embeds=inputs.embeds, image_features=features,
        )
        inputs.embeds = inputs.embeds.masked_scatter(placeholders, features)
        inputs.token_types = chat["mm_token_type_ids"]
        return inputs

    def _call(self, inputs: LLMInputs, labels: torch.Tensor | None = None, generate: bool = False, **kwargs):
        inputs, labels = squeeze_pad(inputs, labels)
        if labels is not None:
            kwargs["labels"] = labels
        run = self.model.generate if generate else self.model
        return run(inputs_embeds=inputs.embeds, attention_mask=inputs.mask, token_type_ids=inputs.token_types, **kwargs)


class LlavaOV15Backbone(VLMBackbone):
    """LLaVA-OneVision-1.5: the RICE-ViT vision tower and a Qwen3-8B language model.

    Its Hugging Face remote code does not run under transformers 5 (see
    rice_vit.py). So the language model loads as transformers' own
    Qwen3ForCausalLM, whose weight names match the checkpoint's, and the
    vision tower is our port.

    It reuses Qwen2.5-VL's processor and chat format: images become
    <|vision_start|>, <|image_pad|> tokens, <|vision_end|>. Unlike Qwen3-VL,
    positions are plain 1D. The remote code defines a 3D get_rope_index
    but never calls it, so image tokens get ordinary positions. As with
    Gemma, nothing is passed for positions.
    """

    image_kwargs = {"min_pixels": VISUAL_PIXELS, "max_pixels": VISUAL_PIXELS}
    # At most one token per 28x28 pixels: 14x14 patches, merged 2x2.
    image_tokens = VISUAL_PIXELS // 28**2
    # VFA's lmms-eval wrapper (models/simple/llava_onevision1_5.py) defaults.
    reference_image_kwargs = {"min_pixels": 256 * 28 * 28, "max_pixels": 1605632}

    def __init__(self, model_id: str) -> None:
        """model_id is a Hub id, or a local folder in the same layout (the VFA-merged model)."""
        super().__init__()
        path = model_id if os.path.isdir(model_id) else snapshot_download(model_id, cache_dir=HF_CACHE)
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        self.image_token_id = config["image_token_id"]
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = Qwen3ForCausalLM.from_pretrained(path, config=self._text_config(config["text_config"]), dtype=torch.bfloat16)
        self.visual = RiceViT(config["vision_config"])
        self.visual.load_state_dict(self._vision_weights(path), strict=True)
        self.visual.to(torch.bfloat16)
        self.freeze()

    @staticmethod
    def _text_config(text: dict) -> Qwen3Config:
        keys = [
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "hidden_act", "max_position_embeddings", "rms_norm_eps",
            "attention_bias", "tie_word_embeddings",
        ]
        return Qwen3Config(
            **{k: text[k] for k in keys},
            rope_parameters={"rope_type": "default", "rope_theta": text["rope_theta"]},
        )

    @staticmethod
    def _vision_weights(path: str) -> dict[str, torch.Tensor]:
        """Read only the "visual.*" weights from the checkpoint shards, without the prefix."""
        weights = {}
        for shard in glob.glob(os.path.join(path, "*.safetensors")):
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    if key.startswith("visual."):
                        weights[key[len("visual."):]] = f.get_tensor(key)
        return weights

    def _image_features(self, pixel_values: torch.Tensor, image_grid: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """The image tokens of all images end to end, and how many tokens each image has."""
        features = self.visual(pixel_values.to(self.dtype), image_grid).to(self.dtype)
        n_tokens = (image_grid.prod(dim=-1) // 4).tolist()  # the merger joins 2x2 patches
        return features, n_tokens

    def embed_vision(self, image: dict) -> LLMInputs:
        """Each row becomes <|vision_start|>, the image tokens, then <|vision_end|>, padded to the same length."""
        features, n_tokens = self._image_features(image["pixel_values"], image["image_grid_thw"])
        embeds, mask = pad_images(features, n_tokens)
        device = features.device
        start = self.embed_tokens(torch.full((len(n_tokens), 1), self.tokenizer.convert_tokens_to_ids("<|vision_start|>"), device=device))
        end = self.embed_tokens(torch.full((len(n_tokens), 1), self.tokenizer.convert_tokens_to_ids("<|vision_end|>"), device=device))
        return LLMInputs.cat([start, LLMInputs(embeds, mask, torch.ones_like(mask)), end])

    def merge_vision(self, chat: dict) -> LLMInputs:
        inputs = self.embed_tokens(chat["input_ids"], chat["attention_mask"])
        if "pixel_values" not in chat:
            return inputs
        features, _ = self._image_features(chat["pixel_values"], chat["image_grid_thw"])
        placeholders = (chat["input_ids"] == self.image_token_id).unsqueeze(-1).expand_as(inputs.embeds)
        if placeholders.sum() != features.numel():
            raise ValueError(f"{int(placeholders[..., 0].sum())} image placeholders but {len(features)} image tokens")
        inputs.embeds = inputs.embeds.masked_scatter(placeholders, features)
        inputs.token_types = chat["mm_token_type_ids"]
        return inputs

    def _call(self, inputs: LLMInputs, labels: torch.Tensor | None = None, generate: bool = False, **kwargs):
        inputs, labels = squeeze_pad(inputs, labels)
        if labels is not None:
            kwargs["labels"] = labels
        run = self.model.generate if generate else self.model
        return run(inputs_embeds=inputs.embeds, attention_mask=inputs.mask, **kwargs)


class EvalOnlyBackbone(VLMBackbone):
    """A comparison model that is only evaluated directly: Pangea-7B (LLaVA-NeXT) or Aya Vision.

    Both are LLaVA-style models in transformers: a vision tower, a projector,
    and image placeholder tokens in the chat. This class runs them through
    the same Predictor as our backbones, so they get the same prompts and
    scoring. It has no embed_vision, so it cannot train a mapping.

    Images use each model's own default processing, as in its paper:
    Pangea tiles each image at up to 672x672 (LLaVA-NeXT "any resolution"),
    and Aya Vision uses up to 12 tiles of 364x364 plus a thumbnail.
    """

    def __init__(self, model_id: str) -> None:
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=HF_CACHE)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, cache_dir=HF_CACHE, dtype=torch.bfloat16)
        config = self.model.config
        self.image_token_id = getattr(config, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = config.image_token_index
        if model_id == BACKBONES["pangea-7b"][1]:
            # Pangea's CLIP adds one CLS token. LlavaNextProcessor includes
            # it before "default" subtracts one, even when the saved processor
            # config omits num_additional_image_tokens.
            self.processor.num_additional_image_tokens = 1
            self.processor.patch_size = config.vision_config.patch_size
            self.processor.vision_feature_select_strategy = config.vision_feature_select_strategy
        elif getattr(self.processor, "vision_feature_select_strategy", "") is None:
            self.processor.vision_feature_select_strategy = config.vision_feature_select_strategy
        self.freeze()

    @property
    def end_id(self) -> int | list[int]:
        """The model's own stop tokens, from its generation config."""
        return self.model.generation_config.eos_token_id

    def render_chat(self, messages: list[dict], image: Image.Image | None = None, max_len: int | None = None) -> dict:
        """Aya Vision's processor has a chat template. Pangea's does not.

        Pangea's tokenizer template only takes plain-string content. So the
        chat is written as text with <image> on its own line before the last
        message, as in Pangea's own inference code, and the processor then
        expands <image> into the right number of placeholders.
        """
        if self.processor.chat_template:
            return super().render_chat(messages, image, max_len)
        messages = [dict(m) for m in messages]
        if image is not None:
            messages[-1]["content"] = f"{self.processor.image_token}\n{messages[-1]['content']}"
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return dict(self.processor(text=[text], images=[image] if image is not None else None, return_tensors="pt"))

    def merge_vision(self, chat: dict) -> LLMInputs:
        inputs = self.embed_tokens(chat["input_ids"], chat["attention_mask"])
        if "pixel_values" not in chat:
            return inputs
        config = self.model.config
        extra = {"image_sizes": chat["image_sizes"]} if "image_sizes" in chat else {}
        features = self.model.model.get_image_features(
            pixel_values=chat["pixel_values"].to(self.dtype),
            vision_feature_layer=config.vision_feature_layer,
            vision_feature_select_strategy=config.vision_feature_select_strategy,
            return_dict=True, **extra,
        ).pooler_output
        # LLaVA-NeXT returns one tensor per image; Aya Vision one [tiles, tokens, D] tensor.
        features = torch.cat(features) if isinstance(features, (list, tuple)) else features
        features = features.reshape(-1, features.size(-1)).to(self.dtype)
        placeholders = (chat["input_ids"] == self.image_token_id).unsqueeze(-1).expand_as(inputs.embeds)
        if placeholders.sum() != features.numel():
            raise ValueError(f"{int(placeholders[..., 0].sum())} image placeholders but {len(features)} image tokens")
        inputs.embeds = inputs.embeds.masked_scatter(placeholders, features)
        return inputs

    def _call(self, inputs: LLMInputs, labels: torch.Tensor | None = None, generate: bool = False, **kwargs):
        inputs, labels = squeeze_pad(inputs, labels)
        if labels is not None:
            kwargs["labels"] = labels
        run = self.model.generate if generate else self.model
        return run(inputs_embeds=inputs.embeds, attention_mask=inputs.mask, **kwargs)


BACKBONE_CLASSES = {
    "qwen3vl": Qwen3VLBackbone, "gemma3": Gemma3Backbone, "llava-ov-1.5": LlavaOV15Backbone, "eval-only": EvalOnlyBackbone,
}


def load_backbone(name: str) -> VLMBackbone:
    family, model_id = BACKBONES[name]
    return BACKBONE_CLASSES[family](model_id)
