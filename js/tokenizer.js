// LimegemRaptor - JS port of the LimeScript tokenizer (must match limescript_lm/tokenizer.py)
// Type-aware pre-tokenization + BPE merges, exact whitespace handling.

const SPECIALS = ["<pad>", "<bos>", "<eos>", "<prompt>", "<code>", "<error>"];
const KEYWORDS = new Set(["game","entity","component","scene","fn","on","let","if","else","for","in","while","match",
  "return","break","continue","try","catch","spawn","despawn","emit","true","false","nil",
  "and","or","not","uses","at","every","collide","start","update","input","fixed_update"]);
const MULTI_OPS = ["==","!=","<=",">=","..","+=","-=","*=","/=","=>"];
const SINGLE_OPS = new Set("+-*/%=<>(),[]{}:;.".split(""));
const SPACE_MARK = "\u2581";

const WORD_RE = /^[A-Za-z_][A-Za-z0-9_]*/;
const NUM_RE = /^\d+(?:\.\d+)?/;
const STR_RE = /^"(?:[^"\\]|\\.)*"/;

export class LimeTokenizer {
  constructor(data) {
    this.vocab = new Map(); // piece -> id
    data.vocab.forEach((p, i) => this.vocab.set(p, i));
    this.idToPiece = data.vocab.slice();
    this.merges = data.merges.map(m => m[0] + "\u0000" + m[1]);
    this.rank = new Map();
    this.merges.forEach((m, i) => this.rank.set(m, i));
    this.wordCache = new Map();
    this.specialIds = {};
    for (const s of SPECIALS) this.specialIds[s] = this.vocab.get(s);
  }

  encodeWithMarkers(text) {
    const ids = [];
    const re = /(<bos>|<eos>|<prompt>|<code>|<error>)/g;
    let last = 0, m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) ids.push(...this.encode(text.slice(last, m.index)));
      ids.push(this.vocab.get(m[1]));
      last = m.index + m[1].length;
    }
    if (last < text.length) ids.push(...this.encode(text.slice(last)));
    return ids;
  }

  encode(text) {
    const ids = [];
    for (const piece of this.pretokenize(text)) {
      const hit = this.vocab.get(piece);
      if (hit !== undefined) { ids.push(hit); continue; }
      ids.push(...this.bpe(piece));
    }
    return ids;
  }

  pretokenize(text) {
    const out = [];
    let pending = 0;
    const emit = (piece) => {
      if (pending > 0) {
        for (let i = 0; i < pending - 1; i++) out.push(SPACE_MARK);
        piece = SPACE_MARK + piece;
        pending = 0;
      }
      out.push(piece);
    };
    let i = 0;
    while (i < text.length) {
      const c = text[i];
      if (c === "\n") { emit("\n"); i++; continue; }
      if (c === " " || c === "\t") {
        let j = i;
        while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
        if (j < text.length && text[j] === "\n") { pending = 0; i = j; continue; }
        pending = j - i;
        i = j;
        continue;
      }
      if (c === '"') {
        const m = STR_RE.exec(text.slice(i));
        if (m) { emit(m[0]); i += m[0].length; continue; }
        emit('"'); i++; continue;
      }
      if (c >= "0" && c <= "9") {
        const m = NUM_RE.exec(text.slice(i));
        const s = m[0];
        for (let k = 0; k < s.length; k += 5) emit(s.slice(k, k + 5));
        i += s.length;
        continue;
      }
      const wm = WORD_RE.exec(text.slice(i));
      if (wm) { emit(wm[0]); i += wm[0].length; continue; }
      let matched = false;
      for (const op of MULTI_OPS) {
        if (text.startsWith(op, i)) { emit(op); i += op.length; matched = true; break; }
      }
      if (matched) continue;
      emit(c);
      i++;
    }
    return out;
  }

  bpe(piece) {
    const cached = this.wordCache.get(piece);
    if (cached) return cached;
    let syms = [...piece];
    while (syms.length > 1) {
      let best = null, bi = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = this.rank.get(syms[i] + "\u0000" + syms[i + 1]);
        if (r !== undefined && (best === null || r < best)) { best = r; bi = i; }
      }
      if (best === null) break;
      syms = syms.slice(0, bi).concat([syms[bi] + syms[bi + 1]]).concat(syms.slice(bi + 2));
    }
    const ids = [];
    for (const s of syms) {
      const hit = this.vocab.get(s);
      if (hit !== undefined) ids.push(hit);
      else for (const ch of s) ids.push(this.vocab.get(ch) ?? 0);
    }
    this.wordCache.set(piece, ids);
    return ids;
  }

  decode(ids) {
    let out = "";
    for (const id of ids) out += this.idToPiece[id] ?? "";
    return out.split(SPACE_MARK).join(" ");
  }
}
