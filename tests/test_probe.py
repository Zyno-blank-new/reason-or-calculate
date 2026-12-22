"""Teacher-forced probes: reversible pruning, the logit lens, and number positions."""
import copy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rorc.model import prune_layers
from rorc.probe import layers_removed, score_items, summarize_scores, token_positions
from rorc.stepcalc import audit_steps


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, eos_token_id=96, pad_token_id=0,
        tie_word_embeddings=False)).eval()


def items():
    torch.manual_seed(1)
    out = []
    for i, n in enumerate((12, 9, 15)):
        ids = torch.randint(1, 96, (n,)).tolist()
        out.append({"id": f"x-{i}", "input_ids": ids,
                    "numbers": {"operand": [[2, 3], [5]], "result": [[n - 3, n - 2]], "answer": [[n - 1]]}})
    return out


def test_layers_removed_is_reversible_and_equals_pruning(model):
    ids = torch.randint(1, 96, (2, 10))
    with torch.no_grad():
        before = model(ids).logits
        with layers_removed(model, [1, 3]):
            inside = model(ids).logits
            assert len(model.model.layers) == 3 and model.config.num_hidden_layers == 3
        after = model(ids).logits
        pruned = prune_layers(copy.deepcopy(model), [1, 3])(ids).logits
    assert torch.equal(before, after) and torch.allclose(inside, pruned)
    assert [b.self_attn.layer_idx for b in model.model.layers] == list(range(5))
    assert model.config.num_hidden_layers == 5 and not hasattr(model, "pruned_from")


def test_logit_lens_last_layer_equals_model_output(model):
    """hidden_states[-1] is already normalised; the lens must not normalise it twice."""
    its = items()
    lens = summarize_scores(score_items(model, its, all_layers=True, batch_size=2))
    out = summarize_scores(score_items(model, its, all_layers=False, batch_size=2))
    for c in ("operand", "result", "answer"):
        assert len(lens[c]["logp"]) == 6  # embeddings + 5 blocks
        assert abs(lens[c]["logp"][-1] - out[c]["logp"][0]) < 1e-4
        assert lens[c]["top1"][-1] == out[c]["top1"][0]


def test_batching_and_padding_do_not_change_scores(model):
    a = score_items(model, items(), batch_size=1)
    b = score_items(model, items(), batch_size=3)
    for x, y in zip(a, b):
        assert torch.allclose(torch.tensor(x["result"]["logp"]), torch.tensor(y["result"]["logp"]), atol=1e-4)


def test_token_positions_and_step_spans():
    text = "So 16 - 3 = 13 eggs"
    steps = audit_steps(text)
    assert [text[a:b] for a, b in steps[0]["operand_spans"]] == ["16", "3"]
    assert text[slice(*steps[0]["result_span"])] == "13"
    offsets = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 9), (9, 11), (11, 12), (12, 13), (13, 14), (14, 19)]
    assert token_positions(offsets, steps[0]["result_span"], text) == [8, 9]   # '1', '3'
    assert token_positions(offsets, steps[0]["operand_spans"][0], text) == [2, 3]


def test_units_are_not_operands():
    steps = audit_steps("\\[ 3 \\text{ 2-liter bottles} \\times 60 = 180 \\]")
    text = "\\[ 3 \\text{ 2-liter bottles} \\times 60 = 180 \\]"
    assert [text[a:b] for a, b in steps[0]["operand_spans"]] == ["3", "60"]
