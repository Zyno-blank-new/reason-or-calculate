"""The single-pass calculator (rorc.generate.CalculatorWriter) with a fake tokenizer and a scripted model,
and LayerSwitch (rorc.model) on a tiny random Qwen2 model."""
import copy

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rorc.generate import CalculatorWriter
from rorc.model import LayerSwitch, prune_layers

VOCAB = ["<eos>", "<pad>", " =", "=$", "=\n", "= ", " ", "-", "+", "*", "\n", "x"] + [str(d) for d in range(10)]
EOS, PAD = 0, 1


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            best = max((t for t in VOCAB[2:] if text.startswith(t, i)), key=len)
            ids.append(VOCAB.index(best))
            i += len(best)
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i in (EOS, PAD)))


def run(script: str, cap: int = 100, prompt=(9, 9)):
    """Greedy decoding where the 'model' always prefers the next token of ``script``."""
    tok = FakeTok()
    wanted = tok.encode(script) + [EOS]
    eq = torch.tensor(["=" in t for t in VOCAB])
    writer = CalculatorWriter(tok, len(prompt), 1, eq, {EOS, PAD}, EOS, cap)
    ids = torch.tensor([list(prompt)])
    pos = 0
    for _ in range(60):
        scores = torch.zeros(1, len(VOCAB))
        scores[0, wanted[min(pos, len(wanted) - 1)]] = 1.0
        nxt = int(writer(ids, scores).argmax())
        if not writer.forced[0]:
            pos += 1  # the model's own token: move along the script
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
        if nxt == EOS:
            break
    return tok.decode(ids[0, len(prompt):].tolist()), writer


def test_value_is_written_after_arithmetic_and_equals():
    text, w = run("16 - 3 =\nx")
    assert text == "16 - 3 = 13\nx"
    assert w.calls[0] == [{"expression": "16 - 3", "value": "13"}]
    assert w.written[0] == 3  # ' ', '1', '3'
    assert w.model_tokens[0] == len(FakeTok().encode("16 - 3 =\nx")) and not w.capped[0]


def test_no_value_without_arithmetic_or_after_other_characters():
    text, w = run("x =\n")
    assert text == "x =\n" and w.calls[0] == []
    text, w = run("2 + 2=$\n")  # '=$' continues after the '=': left alone
    assert text == "2 + 2=$\n" and w.calls[0] == []


def test_which_equals_tokens_trigger_the_calculator():
    # fires when the text ends in '=' after spaces or tabs are removed ...
    text, w = run("3 * 4= x")  # token '= ': the value follows the space the model wrote
    assert text == "3 * 4= 12x" and w.calls[0] == [{"expression": "3 * 4", "value": "12"}]
    # ... but not when the '=' token goes on with a newline or a dollar sign (the round-based version
    # would cut these tokens at the '=' and insert the value: the documented difference between them)
    text, w = run("2 + 2=\nx")
    assert text == "2 + 2=\nx" and w.calls[0] == []
    text, w = run("2 + 2=$x")
    assert text == "2 + 2=$x" and w.calls[0] == []


def test_cap_counts_only_model_tokens():
    # 6 model tokens '1',' ','+',' ','1',' =' use the whole budget: no value, as in the round-based version
    text, w = run("1 + 1 =\nx", cap=6)
    assert text == "1 + 1 =" and w.capped[0] and w.written[0] == 0
    # with one more token the value is written (it does not count) and the model writes '\n'
    text, w = run("1 + 1 =\nx", cap=7)
    assert text == "1 + 1 = 2\n" and w.capped[0]
    assert w.model_tokens[0] == 7 and w.written[0] == 2


def tiny(n_layers=6):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      eos_token_id=96, pad_token_id=0, tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).eval()


def test_layer_switch_matches_fresh_pruning():
    model = tiny()
    reference = copy.deepcopy(model)
    switch = LayerSwitch(model)
    x = torch.tensor([[5, 6, 7, 8]])
    for removed in ([2, 4], [1], [], [0, 3, 5]):
        switch.apply(removed)
        fresh = prune_layers(copy.deepcopy(reference), removed)
        assert len(model.model.layers) == 6 - len(removed) == model.config.num_hidden_layers
        assert [b.self_attn.layer_idx for b in model.model.layers] == list(range(6 - len(removed)))
        with torch.no_grad():
            assert torch.allclose(model(x).logits, fresh(x).logits, atol=1e-6)
