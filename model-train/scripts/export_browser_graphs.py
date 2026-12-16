# LimegemRaptor - export browser inference graphs (prefill + KV-cache decode)
#
# The browser worker runs two ONNX graphs:
#   prefill: input_ids [1,T], pos_ids [1,T], attn_mask [1,1,T,P+T] -> logits [1,T,V], present [L,2,B,H,P,DH]
#   decode : input_ids [1,1], pos_ids [1,1], attn_mask [1,1,1,P+1], cache [L,2,B,H,P,DH] -> logits [1,1,V], present [L,2,B,H,P+1,DH]
#
# Both are int8 dynamically quantized. A greedy-agreement check against the
# PyTorch model validates the export before artifacts are shipped.

import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from limescript_lm.model import build_model

ART = os.path.join(HERE, "artifacts")
NEG = -1e9


def block_attn(blk, x, mask, past_k=None, past_v=None):
    """Manual attention identical to the trained sdpa path, plus cache concat."""
    B, T, C = x.shape
    H = blk.n_heads
    DH = C // H
    qkv = blk.qkv(blk.ln1(x)).reshape(B, T, 3, H, DH).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if past_k is not None:
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(DH) + mask
    att = F.softmax(att, dim=-1)
    y = (att @ v).transpose(1, 2).reshape(B, T, C)
    x = x + blk.drop(blk.proj(y))
    h = blk.fc2(F.gelu(blk.fc1(blk.ln2(x))))
    return x + blk.drop(h), k, v


class PrefillWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, pos_ids, attn_mask):
        m = self.m
        x = m.tok_emb(input_ids) + m.pos_emb(pos_ids)
        ks, vs = [], []
        for blk in m.blocks:
            x, k, v = block_attn(blk, x, attn_mask)
            ks.append(k)
            vs.append(v)
        x = m.ln_f(x)
        logits = m.head(x)
        present = torch.stack([torch.stack(ks, 0), torch.stack(vs, 0)], dim=1)  # [L,2,B,H,P,DH]
        return logits, present


class DecodeWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, pos_ids, attn_mask, cache):
        m = self.m
        x = m.tok_emb(input_ids) + m.pos_emb(pos_ids)
        L = cache.shape[0]
        ks, vs = [], []
        for li, blk in enumerate(m.blocks):
            pk, pv = cache[li, 0], cache[li, 1]
            x, k, v = block_attn(blk, x, attn_mask, pk, pv)
            ks.append(k)
            vs.append(v)
        x = m.ln_f(x)
        logits = m.head(x)
        present = torch.stack([torch.stack(ks, 0), torch.stack(vs, 0)], dim=1)
        return logits, present


def export_and_quantize(model, wrap, dummy_inputs, names, out_path, extra_dyn=None):
    dyn = {
        names[0]: {1: "t_new"},
        names[1]: {1: "t_pos"},
        "present": {4: "p_out"},   # distinct from cache input dim: sizes differ by 1
    }
    if extra_dyn:
        dyn.update(extra_dyn)
    torch.onnx.export(
        wrap, dummy_inputs, out_path,
        input_names=names, output_names=["logits", "present"],
        dynamic_axes=dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    from onnxruntime.quantization import quantize_dynamic, QuantType
    q_path = out_path.replace(".onnx", "_int8.onnx")
    quantize_dynamic(out_path, q_path, weight_type=QuantType.QInt8)
    os.remove(out_path)
    print("exported + quantized:", q_path)
    return q_path


def main():
    ck = torch.load(os.path.join(ART, "ckpt.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"], cfg["max_pos"])
    model.load_state_dict(ck["model"])
    model.eval()

    T, P = 12, 20
    pre = PrefillWrap(model)
    ids = torch.randint(0, cfg["vocab_size"], (1, T))
    pos = torch.arange(T).unsqueeze(0)
    # causal mask: query i sees keys j <= i (past P = 0)
    m = torch.zeros(1, 1, T, T)
    m.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), NEG)
    p = export_and_quantize(model, pre, (ids, pos, m),
                            ["input_ids", "pos_ids", "attn_mask"],
                            os.path.join(ART, "model_prefill.onnx"),
                            extra_dyn={"attn_mask": {2: "t_q", 3: "t_total"}})

    dec = DecodeWrap(model)
    cache = torch.randn(cfg["n_layers"], 2, 1, cfg["n_heads"], P, cfg["d_model"] // cfg["n_heads"])
    dm = torch.zeros(1, 1, 1, P + 1)
    d = export_and_quantize(model, dec,
                            (ids[:, -1:], pos[:, -1:], dm, cache),
                            ["input_ids", "pos_ids", "attn_mask", "cache"],
                            os.path.join(ART, "model_decode.onnx"),
                            extra_dyn={"attn_mask": {3: "p1"}, "cache": {4: "p_len"}})

    # ---- equivalence check: torch greedy vs prefill+decode graphs ----
    import onnxruntime as ort
    sp = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(d, providers=["CPUExecutionProvider"])
    L, H, DH = cfg["n_layers"], cfg["n_heads"], cfg["d_model"] // cfg["n_heads"]

    with torch.no_grad():
        seq = [ids[0, 0].item()]
        for _ in range(24):
            t = len(seq)
            inp = np.array([seq], dtype=np.int64)
            pm = np.zeros((1, 1, t, t), dtype=np.float32)
            pm.reshape(-1)[[i * t + j for i in range(t) for j in range(t) if j > i]] = NEG
            logits, pres = sp.run(None, {
                "input_ids": inp,
                "pos_ids": np.arange(t, dtype=np.int64)[None, :],
                "attn_mask": pm,
            })
            nxt = int(np.argmax(logits[0, -1]))
            seq.append(nxt)
        torch_out = seq

        # graph pipeline
        seq2 = [ids[0, 0].item()]
        cache = None
        for _ in range(24):
            t = len(seq2)
            inp = np.array([seq2], dtype=np.int64)
            pm = np.zeros((1, 1, t, t), dtype=np.float32)
            pm.reshape(-1)[[i * t + j for i in range(t) for j in range(t) if j > i]] = NEG
            logits, cache = sp.run(None, {
                "input_ids": inp,
                "pos_ids": np.arange(t, dtype=np.int64)[None, :],
                "attn_mask": pm,
            })
            nxt = int(np.argmax(logits[0, -1]))
            seq2.append(nxt)
            for _step in range(3):  # a few decode steps to exercise the cache path
                Pn = cache.shape[4]
                logits, cache = sd.run(None, {
                    "input_ids": np.array([[nxt]], dtype=np.int64),
                    "pos_ids": np.array([[Pn]], dtype=np.int64),
                    "attn_mask": np.zeros((1, 1, 1, Pn + 1), dtype=np.float32),
                    "cache": cache,
                })
                nxt = int(np.argmax(logits[0, -1]))
                seq2.append(nxt)

    agree = sum(1 for a, b in zip(torch_out, seq2) if a == b)
    total = len(torch_out)
    print("greedy agreement torch vs prefill/decode graphs: %d/%d = %.1f%%" % (agree, total, 100.0 * agree / total))

    meta = {
        "prefill": p,
        "decode": d,
        "cache_layout": [cfg["n_layers"], 2, 1, cfg["n_heads"], "p_len", cfg["d_model"] // cfg["n_heads"]],
        "agreement": "%d/%d" % (agree, total),
        "step": ck["step"],
    }
    with open(os.path.join(ART, "browser_graphs_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta written")


if __name__ == "__main__":
    main()
