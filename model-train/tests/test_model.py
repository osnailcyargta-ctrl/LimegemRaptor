# LimegemRaptor - model unit tests: parameter count, forward pass, tokenizer roundtrip
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HERE_PARENT = os.path.dirname(HERE)
sys.path.insert(0, HERE_PARENT)
from limescript_lm.tokenizer import Tokenizer
from limescript_lm.model import build_model


def test_param_count_in_target_range():
    model = build_model(vocab_size=2864)
    n = model.num_params()
    assert 20_000_000 <= n <= 30_000_000, "params %d outside 20-30M target" % n


def test_forward_shapes():
    import torch
    model = build_model(vocab_size=2864)
    x = torch.randint(0, 2864, (2, 16))
    logits, loss = model(x, x.clone())
    assert logits.shape == (2, 16, 2864)
    assert loss.item() > 0


def test_tokenizer_exact_roundtrip():
    tok = Tokenizer.load(os.path.join(HERE_PARENT, "artifacts", "tokenizer.json"))
    samples = []
    with open(os.path.join(HERE_PARENT, "data", "train_pairs.jsonl")) as f:
        for line in f:
            r = __import__("json").loads(line)
            samples.append(r["code"])
            if len(samples) >= 30:
                break
    ok = 0
    for s in samples:
        if tok.decode(tok.encode(s)) == s:
            ok += 1
    assert ok == len(samples), "roundtrip %d/%d" % (ok, len(samples))


def test_tokenizer_type_aware_pretokens():
    tok = Tokenizer.load(os.path.join(HERE_PARENT, "artifacts", "tokenizer.json"))
    ids = tok.encode('on update(dt) {\n    h.body.velocity_x = 230\n}')
    text = tok.decode(ids)
    assert 'h.body.velocity_x' in text
    assert tok.vocab["<eos>"] > 0 and tok.vocab["<code>"] > 0


def test_corpus_token_stream_valid():
    meta_p = os.path.join(HERE_PARENT, "artifacts", "corpus_meta.json")
    if not os.path.exists(meta_p):
        return
    import json
    meta = json.load(open(meta_p))
    assert meta["train_tokens"] > 1_000_000
