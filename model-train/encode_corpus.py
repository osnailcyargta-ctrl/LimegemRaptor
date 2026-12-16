# LimegemRaptor - encode dataset to a flat token stream for causal LM training
import json, os, glob, sys, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from limescript_lm.tokenizer import Tokenizer

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "artifacts")
tok = None
V = None
MARK_RE = re.compile(r'(<bos>|<eos>|<prompt>|<code>|<error>)')


def enc(text):
    ids = []
    for part in MARK_RE.split(text):
        if part in V:
            ids.append(V[part])
        elif part:
            ids.extend(tok.encode(part))
    return ids


def render_pairs(path, cap_code=900):
    seqs = []
    for line in open(path):
        r = json.loads(line)
        prompt = r.get("prompt", "")
        code = r.get("code", "")
        if len(code) > cap_code * 6:
            continue
        seq = [V["<bos>"]]
        seq += enc("<prompt> " + prompt)
        seq += [V["<eos>"]]
        seq += enc("<code> " + code)
        seq += [V["<eos>"]]
        seqs.append(seq)
    return seqs


def render_lm(path, cap=600):
    seqs = []
    for line in open(path):
        r = json.loads(line)
        code = r.get("code", "")
        if len(code) > cap * 6:
            continue
        seq = [V["<bos>"]]
        seq += enc("<code> " + code)
        seq += [V["<eos>"]]
        seqs.append(seq)
    return seqs


if __name__ == "__main__":
    tok = Tokenizer.load(os.path.join(OUT, "tokenizer.json"))
    V = tok.vocab
    seqs = []
    seqs += render_pairs(os.path.join(DATA, "train_pairs.jsonl"))
    seqs += render_pairs(os.path.join(DATA, "fix_pairs.jsonl"))
    seqs += render_pairs(os.path.join(DATA, "modify_pairs.jsonl"))
    seqs += render_lm(os.path.join(DATA, "lm_samples.jsonl"))
    rng = np.random.default_rng(42)
    order = rng.permutation(len(seqs))
    n_val = max(1, int(len(order) * 0.02))
    val_ids = set(order[:n_val].tolist())
    train_tokens, val_tokens = [], []
    for i, s in enumerate(seqs):
        (val_tokens if i in val_ids else train_tokens).extend(s)
    train = np.array(train_tokens, dtype=np.int32)
    val = np.array(val_tokens, dtype=np.int32)
    os.makedirs(OUT, exist_ok=True)
    train.tofile(os.path.join(OUT, "train.bin"))
    val.tofile(os.path.join(OUT, "val.bin"))
    meta = {"vocab_size": tok.vocab_size, "train_tokens": int(train.size),
            "val_tokens": int(val.size), "n_seqs": len(seqs)}
    with open(os.path.join(OUT, "corpus_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("train_tokens=%d val_tokens=%d vocab=%d seqs=%d" %
          (train.size, val.size, tok.vocab_size, len(seqs)))
