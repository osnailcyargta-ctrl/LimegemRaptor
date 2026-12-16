# LimegemRaptor - custom tokenizer optimized for LimeScript
# Type-aware pre-tokenization (keywords/ops atomic, strings/numbers/words BPE) + BPE merges.
import json, os, re, collections

SPECIALS = ["<pad>", "<bos>", "<eos>", "<prompt>", "<code>", "<error>"]
KEYWORDS = ["game","entity","component","scene","fn","on","let","if","else","for","in","while","match",
            "return","break","continue","try","catch","spawn","despawn","emit","true","false","nil",
            "and","or","not","uses","at","every","collide","start","update","input","fixed_update"]
MULTI_OPS = ["==","!=","<=",">=","..","+=","-=","*=","/=","=>"]
SINGLE_OPS = list("+-*/%=<>(),[]{}:;.")
SPACE_MARK = "\u2581"  # ▁

WORD_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
NUM_RE = re.compile(r'\d+(?:\.\d+)?')

def pretokenize(text):
    """-> list of (piece, atomic?) ; exact-whitespace: space runs become standalone SPACE_MARKs
    plus a SPACE_MARK prefix attached to the following piece."""
    out = []
    state = {"pending": 0}
    def emit(piece, atomic):
        p = state["pending"]
        if p > 0:
            for _ in range(p - 1):
                out.append((SPACE_MARK, True))
            piece = SPACE_MARK + piece
            state["pending"] = 0
        out.append((piece, atomic))
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\n":
            emit("\n", True); i += 1; continue
        if c in " \t":
            j = i
            while j < n and text[j] in " \t":
                j += 1
            if j < n and text[j] == "\n":
                state["pending"] = 0
                i = j; continue
            state["pending"] = j - i
            i = j; continue
        if c == '"':
            m = re.match(r'"(?:[^"\\]|\\.)*"', text[i:])
            if m:
                emit(m.group(0), False); i += m.end(); continue
            emit('"', True); i += 1; continue
        if c.isdigit():
            m = NUM_RE.match(text, i)
            s = m.group(0)
            for k2 in range(0, len(s), 5):
                emit(s[k2:k2+5], True)
            i = m.end(); continue
        if WORD_RE.match(text, i):
            m = WORD_RE.match(text, i)
            w = m.group(0)
            emit(w, w in KEYWORDS)
            i = m.end(); continue
        matched = False
        for op in MULTI_OPS:
            if text.startswith(op, i):
                emit(op, True); i += len(op); matched = True; break
        if matched:
            continue
        emit(c, True)  # any other character (', ?, &, etc.) — never silently dropped
        i += 1
    return out

class Tokenizer:
    def __init__(self):
        self.vocab = {}
        self.merges = []
        self.merge_rank = {}
        self.atomic_pieces = set()
        self.word_cache = {}
        for i, s in enumerate(SPECIALS):
            self._add(s)
        for ch in SPACE_MARK + "\n":
            self._add(ch)
        for ch in "abcdefghijklmnopqrstuvwxyz":
            self._add(ch); self._add(ch.upper())
        for ch in "0123456789":
            self._add(ch)
        for ch in "\"+-*/%=<>(),[]{}:;.!_# '?!&|@~^`\\-":
            self._add(ch)
        for o in range(33, 127):
            self._add(chr(o))
        for kw in KEYWORDS:
            self._add(kw)
        for op in MULTI_OPS:
            self._add(op)

    def _add(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, texts, target_vocab=6000, verbose=True):
        corpus = collections.Counter()
        for t in texts:
            for piece, atomic in pretokenize(t):
                if not atomic:
                    corpus[piece] += 1
        words = {w: list(w) for w in corpus}
        for w in words:
            for c in w:
                self._add(c)
        pair_counts = collections.Counter()
        where = collections.defaultdict(set)
        for w, cnt in corpus.items():
            syms = words[w]
            for a, b in zip(syms, syms[1:]):
                pair_counts[(a, b)] += cnt
                where[(a, b)].add(w)
        n_merges = max(0, target_vocab - len(self.vocab))
        for mi in range(n_merges):
            if not pair_counts:
                break
            best, bc = max(pair_counts.items(), key=lambda kv: kv[1])
            if bc < 2:
                break
            new = best[0] + best[1]
            self.merges.append(best)
            self.merge_rank[best] = mi
            self._add(new)
            affected = where.pop(best, set())
            for w in affected:
                cnt = corpus[w]
                old = words[w]
                for a, b in zip(old, old[1:]):
                    key = (a, b)
                    if key in pair_counts:
                        pair_counts[key] -= cnt
                        if pair_counts[key] <= 0:
                            del pair_counts[key]
                        if key in where:
                            where[key].discard(w)
                nsyms, j = [], 0
                while j < len(old):
                    if j < len(old) - 1 and old[j] == best[0] and old[j+1] == best[1]:
                        nsyms.append(new); j += 2
                    else:
                        nsyms.append(old[j]); j += 1
                words[w] = nsyms
                for a, b in zip(nsyms, nsyms[1:]):
                    pair_counts[(a, b)] += cnt
                    where[(a, b)].add(w)
            if verbose and mi % 500 == 0:
                print("merge %d vocab %d best %r x%d" % (mi, len(self.vocab), best, bc), flush=True)
        self.word_cache = {}

    def _bpe(self, piece):
        if piece in self.word_cache:
            return self.word_cache[piece]
        syms = [c for c in piece]
        while len(syms) > 1:
            best, bi = None, None
            for i in range(len(syms) - 1):
                r = self.merge_rank.get((syms[i], syms[i+1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            syms[bi:bi+2] = [syms[bi] + syms[bi+1]]
        ids = []
        for s in syms:
            if s in self.vocab:
                ids.append(self.vocab[s])
            else:
                for c in s:
                    ids.append(self.vocab.get(c, self.vocab["<pad>"]))
        self.word_cache[piece] = ids
        return ids

    def encode(self, text):
        ids = []
        for piece, atomic in pretokenize(text):
            if piece in self.vocab:
                ids.append(self.vocab[piece])
            else:
                ids.extend(self._bpe(piece))
        return ids

    def decode(self, ids):
        inv = self._inv()
        return "".join(inv.get(i, "") for i in ids).replace(SPACE_MARK, " ")

    def _inv(self):
        if not hasattr(self, "_inv_map"):
            self._inv_map = {i: p for p, i in self.vocab.items()}
        return self._inv_map

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        inv = [None] * len(self.vocab)
        for p, i in self.vocab.items():
            inv[i] = p
        data = {"specials": SPECIALS, "vocab": inv, "merges": [[a, b] for a, b in self.merges],
                "atomic": sorted(self.atomic_pieces)}
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        t = cls()
        t.vocab = {p: i for i, p in enumerate(data["vocab"])}
        t.merges = [tuple(m) for m in data["merges"]]
        t.merge_rank = {m: i for i, m in enumerate(t.merges)}
        t.atomic_pieces = set(data.get("atomic", []))
        t.word_cache = {}
        t._inv_map = {i: p for p, i in t.vocab.items()}
        return t
