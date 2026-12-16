import json, os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from limescript_lm.tokenizer import Tokenizer

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "artifacts")
os.makedirs(OUT, exist_ok=True)

texts = []
for fp in sorted(glob.glob(os.path.join(DATA, "*.jsonl"))):
    if "eval" in fp:
        continue
    for line in open(fp):
        r = json.loads(line)
        texts.append(r.get("prompt", "") + "\n" + r.get("code", ""))

sample = texts
print("BPE training on %d docs" % len(sample), flush=True)
tok = Tokenizer()
tok.train(sample, target_vocab=6000)

ok = 0
for t in sample[:80]:
    if tok.decode(tok.encode(t)) == t:
        ok += 1
print("exact roundtrip: %d/80" % ok, flush=True)
tok.save(os.path.join(OUT, "tokenizer.json"))
print("vocab_size=%d merges=%d saved" % (tok.vocab_size, len(tok.merges)), flush=True)
