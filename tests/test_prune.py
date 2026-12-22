"""Layer pruning on a tiny randomly initialised Qwen2 model (runs on CPU in seconds)."""
import copy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rorc.model import check_pruned, prune_layers


def tiny_config(n_layers=6):
    return Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                       eos_token_id=96, pad_token_id=0, tie_word_embeddings=False)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(tiny_config()).eval()


def test_prune_updates_layers_config_and_cache_indices(model):
    prune_layers(model, [2, 4])
    check_pruned(model, 4)
    assert model.pruned_from["kept"] == [0, 1, 3, 5]
    assert [blk.self_attn.layer_idx for blk in model.model.layers] == [0, 1, 2, 3]


def test_pruned_model_equals_a_natively_shorter_model(model):
    """Removing layers must give exactly the model that has only the kept layers."""
    kept = [0, 1, 3, 5]
    pruned = prune_layers(copy.deepcopy(model), [2, 4])
    native = Qwen2ForCausalLM(tiny_config(len(kept))).eval()
    state = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.layers."):
            old = int(k.split(".")[2])
            if old not in kept:
                continue
            k = k.replace(f"model.layers.{old}.", f"model.layers.{kept.index(old)}.", 1)
        state[k] = v
    native.load_state_dict(state)
    ids = torch.randint(1, 96, (2, 11))
    with torch.no_grad():
        assert torch.allclose(pruned(ids).logits, native(ids).logits, atol=1e-5)


def test_cached_generation_matches_uncached_after_pruning(model):
    """Wrong layer_idx renumbering corrupts the KV cache; greedy output would then differ."""
    prune_layers(model, [1, 4])
    ids = torch.randint(1, 96, (1, 7))
    kw = dict(max_new_tokens=12, do_sample=False, pad_token_id=0, eos_token_id=None)
    with torch.no_grad():
        cached = model.generate(ids, use_cache=True, **kw)
        uncached = model.generate(ids, use_cache=False, **kw)
    assert torch.equal(cached, uncached)


def test_no_removal_leaves_model_unchanged(model):
    ids = torch.randint(1, 96, (1, 9))
    with torch.no_grad():
        before = model(ids).logits.clone()
        prune_layers(model, [])
        after = model(ids).logits
    check_pruned(model, 6)
    assert torch.equal(before, after)


@pytest.mark.parametrize("bad", [[6], [-1], [2, 2]])
def test_rejects_bad_indices(model, bad):
    with pytest.raises(ValueError):
        prune_layers(model, bad)
