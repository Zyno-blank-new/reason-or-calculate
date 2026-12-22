"""Model loading, chat formatting and permanent depth (layer) pruning.

Pruning removes decoder blocks from the ModuleList and keeps the rest of the model consistent with
the shorter stack: each kept block's ``layer_idx`` (used by the KV cache) is renumbered, and the
config's ``num_hidden_layers`` and per-layer ``layer_types`` are cut to match. Skipping the
renumbering does not crash; it silently corrupts cached generation, so ``check_pruned`` verifies it.

The approach follows Dhoka et al. (2026), github.com/piyushdhoka/depth-pruned-slm-recovery (MIT).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
# Hugging Face commit of MODEL_ID used for every result (the repo has not changed since 2024-09-25).
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def revision_for(model_id: str) -> str | None:
    """The pinned commit for our model; None (latest, or a local path) for any other model."""
    return MODEL_REVISION if model_id == MODEL_ID else None


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(model_id: str = MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision_for(model_id))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # batched generation needs the real tokens at the right end
    return tok


def load_model(model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16, device: str | None = None):
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, revision=revision_for(model_id))
    return model.to(device or pick_device()).eval()


def chat_prompt(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def get_layers(model) -> nn.ModuleList:
    layers = model.model.layers
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"expected model.model.layers to be a ModuleList, got {type(layers)}")
    return layers


def prune_layers(model, removed: list[int]):
    """Remove the decoder blocks at the original indices ``removed``, in place. Returns the model."""
    layers = get_layers(model)
    n = len(layers)
    removed_set = {int(i) for i in removed}
    if len(removed_set) != len(removed):
        raise ValueError(f"duplicate indices in {removed}")
    bad = [i for i in removed_set if not 0 <= i < n]
    if bad:
        raise ValueError(f"indices {bad} out of range for {n} layers")
    kept = [i for i in range(n) if i not in removed_set]

    new_layers = nn.ModuleList([layers[i] for i in kept])
    for new_idx, block in enumerate(new_layers):
        for module in block.modules():
            if hasattr(module, "layer_idx"):
                module.layer_idx = new_idx
    model.model.layers = new_layers

    cfg = model.config
    cfg.num_hidden_layers = len(kept)
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = [cfg.layer_types[i] for i in kept]
    model.pruned_from = {"n_layers": n, "removed": sorted(removed_set), "kept": kept}
    return model


def check_pruned(model, expected_layers: int) -> None:
    """Fail loudly if the layer stack, config or cache indices disagree after pruning."""
    layers = get_layers(model)
    assert len(layers) == expected_layers, (len(layers), expected_layers)
    assert model.config.num_hidden_layers == expected_layers, model.config.num_hidden_layers
    types = getattr(model.config, "layer_types", None)
    if types is not None:
        assert len(types) == expected_layers, len(types)
    for new_idx, block in enumerate(layers):
        idxs = {m.layer_idx for m in block.modules() if hasattr(m, "layer_idx")}
        assert idxs <= {new_idx}, (new_idx, idxs)


class LayerSwitch:
    """Try many sets of removed layers on one loaded model, without reloading it (used by the search).

    ``apply(removed)`` restores the full stack and config, then prunes ``removed`` with ``prune_layers``
    and checks the result, so each set is removed from the original model, never from a pruned one.
    """

    def __init__(self, model):
        self.model = model
        self.layers = list(get_layers(model))
        self.layer_types = list(model.config.layer_types) if getattr(model.config, "layer_types", None) else None

    def apply(self, removed: list[int]):
        self.model.model.layers = nn.ModuleList(self.layers)
        self.model.config.num_hidden_layers = len(self.layers)
        if self.layer_types is not None:
            self.model.config.layer_types = list(self.layer_types)
        prune_layers(self.model, list(removed))
        check_pruned(self.model, len(self.layers) - len(set(removed)))
        return self.model
