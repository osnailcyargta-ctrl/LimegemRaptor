# LimegemRaptor - generation from a trained checkpoint or ONNX model
#
# Decoding strategy: the model is trained on templated LimeScript and, like
# every small LM, can fall into a repetition loop at the tail of a program.
# Instead of distorting the distribution with heavy repetition penalties
# (which corrupts structural tokens like `ui.text(` or indentation), we decode
# greedily (or with mild top-k sampling), detect the onset of an 8-gram
# repetition loop, truncate there, and balance braces. The result feeds the
# same repair pipeline the browser uses.

import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from limescript_lm.tokenizer import Tokenizer

ART = os.path.join(HERE, "artifacts")
MARK_RE = re.compile(r'(<bos>|<eos>|<prompt>|<code>|<error>)')


def encode_prompt(tok, prompt):
    V = tok.vocab
    ids = [V["<bos>"]]
    for part in MARK_RE.split("<prompt> " + prompt):
        if part in V:
            ids.append(V[part])
        elif part:
            ids.extend(tok.encode(part))
    ids.append(V["<eos>"])
    ids.append(V["<code>"])
    return ids


def decode_continuation(tok, ids):
    text = tok.decode(ids)
    if "<code>" in text:
        text = text.split("<code>", 1)[1]
    text = text.replace("<eos>", "").replace("<pad>", "")
    return text.strip()


def truncate_repetition_loop(ids, ngram=8):
    """Cut at the first true repetition spiral: two consecutive identical
    n-grams (the model emitting the same chunk over and over). Legitimate
    repeated structures in templated code are not consecutive, so they pass."""
    n = len(ids)
    for i in range(0, max(0, n - 2 * ngram) + 1):
        if ids[i:i + ngram] == ids[i + ngram:i + 2 * ngram]:
            return ids[:i + ngram]
    return ids


def balance_braces(code):
    """Append missing closing braces (string/comment aware)."""
    depth = 0
    in_str = None
    i = 0
    while i < len(code):
        c = code[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
        elif c in "\"'":
            in_str = c
        elif c == "/" and code[i:i + 2] == "//":
            j = code.find("\n", i)
            i = j if j != -1 else len(code)
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    if depth > 0:
        code = code.rstrip() + ("\n}" * depth) + "\n"
    return code


def cleanup(code):
    code = truncate_and_clean_text(code)
    return balance_braces(code)


def truncate_and_clean_text(code):
    """Drop degenerate fragment lines anywhere in the program (the model can
    spiral mid-program, e.g. repeating `for gx in` with ragged whitespace),
    plus broken trailing lines."""
    lines = code.rstrip().split("\n")
    out = []
    cut_from = max(0, len(lines) - 3)
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped:
            out.append(ln)
            continue
        # degeneration signature: the same identifier/word appears >= 4 times on one line
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", stripped)
        # spiral signature = a LONG identifier repeated >= 4 times; short grid
        # identifiers (hx, hy, dx, cx) repeat constantly in legit conditions
        counts = {}
        for w in words:
            if len(w) > 3:
                counts[w] = counts.get(w, 0) + 1
        is_block_opener = stripped.endswith("{")
        if counts and max(counts.values()) >= 4 and not is_block_opener:
            continue
        # "velocity_y:  gravity:  on_ground:" — chained empty field fragments
        if stripped.count(":") >= 3 and not any(ch.isdigit() or ch == '"' for ch in stripped):
            continue
        # a line that is mostly gaps between tiny fragments (spiral debris)
        if len(stripped) >= 12 and len("".join(words)) < len(stripped) * 0.25 and len(words) >= 4:
            continue
        if idx >= cut_from and stripped.count("(") != stripped.count(")"):
            continue
        out.append(ln)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--no-cleanup", action="store_true")
    ap.add_argument("--ort", action="store_true", help="use artifacts/model_int8.onnx")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = Tokenizer.load(os.path.join(ART, "tokenizer.json"))
    eos = tok.vocab["<eos>"]
    ids = encode_prompt(tok, args.prompt)
    print("prompt tokens: %d" % len(ids), file=sys.stderr)

    gen_loop = ort_loop if args.ort else torch_loop
    ctx = list(ids)
    out_ids = gen_loop(ctx, eos, args)
    out_ids = truncate_repetition_loop(out_ids)

    code = decode_continuation(tok, out_ids)
    if not args.no_cleanup:
        code = cleanup(code)
    print(code)
    if args.out:
        with open(args.out, "w") as f:
            f.write(code)
        print("written to %s (%d tokens generated)" % (args.out, len(out_ids)), file=sys.stderr)


def ort_loop(ctx, eos, args):
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(ART, "model_int8.onnx"),
                                providers=["CPUExecutionProvider"])
    out_ids = []
    for _ in range(args.max_new):
        inp = np.array([ctx[-512:]], dtype=np.int64)
        logits = sess.run(None, {"input_ids": inp})[0][0, -1, :].astype(np.float64)
        nxt = pick(logits, args)
        if nxt == eos:
            break
        ctx.append(nxt)
        out_ids.append(nxt)
    return out_ids


def torch_loop(ctx, eos, args):
    import torch
    from limescript_lm.model import build_model
    ck = torch.load(os.path.join(ART, "ckpt.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"], cfg["max_pos"])
    model.load_state_dict(ck["model"])
    model.eval()
    out_ids = []
    with torch.no_grad():
        for _ in range(args.max_new):
            inp = torch.tensor([ctx[-cfg["max_pos"]:]], dtype=torch.long)
            logits = model(inp)[0, -1, :].float().numpy()
            nxt = pick(logits, args)
            if nxt == eos:
                break
            ctx.append(nxt)
            out_ids.append(nxt)
    return out_ids


def pick(logits, args):
    if args.greedy or args.temperature <= 0:
        return int(np.argmax(logits))
    logits = logits / max(args.temperature, 1e-6)
    if args.top_k and args.top_k < len(logits):
        kth = np.sort(logits)[-args.top_k]
        logits = np.where(logits < kth, -np.inf, logits)
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return int(np.random.choice(len(p), p=p))


if __name__ == "__main__":
    main()
