import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rorc.data import make_split, match_to_originals
from rorc.layers import block_influence, removal_order, spearman


def test_match_to_originals_handles_shuffles_and_number_changes():
    originals = ["Tom has 3 apples and eats 1. How many are left?",
                 "A robe takes 2 bolts of blue fiber and half that much white fiber.",
                 "Josh buys a house for $80,000 and puts in $50,000 of repairs."]
    variants = ["A robe takes 2287720 bolts of blue fiber and half that much white fiber.",
                "Josh buys a house for $8,000,123 and puts in $50 of repairs.",
                "Something unrelated entirely about trains and stations."]
    assert match_to_originals(variants, originals) == [1, 2, None]


def test_split_is_deterministic_and_disjoint():
    ids = [f"gsm8k-{i}" for i in range(300)]
    a, b = make_split(ids, n_dev=50), make_split(ids, n_dev=50)
    assert a == b
    assert len(a["dev"]) == 50 and len(a["test"]) == 250
    assert not set(a["dev"]) & set(a["test"])


def test_block_influence_and_order():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = Qwen2ForCausalLM(cfg).eval()
    bi = block_influence(model, torch.randint(0, 97, (6, 16)), batch_size=4)
    assert bi.shape == (5,) and np.all(bi >= 0) and np.all(bi <= 2)
    order = removal_order(bi)
    assert 0 not in order and sorted(order) == [1, 2, 3, 4]
    assert spearman([1, 2, 3], [2, 4, 9]) == 1.0


def test_spearman_ties_and_constant():
    from rorc.layers import average_ranks
    assert average_ranks([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]
    # scipy.stats.spearmanr([1, 2, 2, 3, 4], [5, 6, 7, 7, 9]) = 0.9210526315789475
    assert abs(spearman([1, 2, 2, 3, 4], [5, 6, 7, 7, 9]) - 0.9210526315789475) < 1e-12
    assert spearman([1, 1, 1], [1, 2, 3]) is None
