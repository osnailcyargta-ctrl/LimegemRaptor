#!/usr/bin/env python3
# LimegemRaptor - v0.5.0 int8 browser graph export.
# Loads the fine-tuned weights from model_fp16.safetensors (ckpt.pt is not in
# git), exports prefill + KV-cache decode graphs, dynamically quantizes both
# to int8, and validates greedy-token agreement against the PyTorch model
# before the artifacts are allowed to ship.
import json, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from limescript_lm.model import build_model
from safetensors.torch import load_file
from export_browser_graphs import PrefillWrap, DecodeWrap, NEG

ART = os.path.join(HERE, "artifacts")


def greedy_torch(model, sp, sd, ids, n_steps=40):
    def mask_t(t):
        m = np.zeros((1, 1, t, t), dtype=np.float32)
        m.reshape(-1)[[i * t + j for i in range(t) for j in range(t) if j > i]] = NEG
        return m
    with torch.no_grad():
        seq = [ids[0, 0].item()]
        for _ in range(n_steps):
            t = len(seq)
            logits, _ = model(torch.tensor([seq]), targets=None)
            seq.append(int(np.argmax(logits[0, -1].numpy())))
    # graph pipeline
    seq2 = [ids[0, 0].item()]
    cache = None
    for i in range(n_steps):
        t = len(seq2)
        logits, cache = sp.run(None, {
            "input_ids": np.array([seq2], dtype=np.int64),
            "pos_ids": np.arange(t, dtype=np.int64)[None, :],
            "attn_mask": mask_t(t),
        })
        nxt = int(np.argmax(logits[0, -1]))
        seq2.append(nxt)
        for _s in range(3):
            Pn = cache.shape[4]
            logits, cache = sd.run(None, {
                "input_ids": np.array([[nxt]], dtype=np.int64),
                "pos_ids": np.array([[Pn]], dtype=np.int64),
                "attn_mask": np.zeros((1, 1, 1, Pn + 1), dtype=np.float32),
                "cache": cache,
            })
            nxt = int(np.argmax(logits[0, -1]))
            seq2.append(nxt)
    return seq, seq2


def main():
    from onnxruntime.quantization import quantize_dynamic, QuantType
    sd16 = load_file(os.path.join(ART, "model_fp16.safetensors"))
    vocab_size, d_model = sd16["tok_emb.weight"].shape
    max_pos, _ = sd16["pos_emb.weight"].shape
    n_layers = sum(1 for k in sd16 if k.endswith(".ln1.weight") and k.startswith("blocks."))
    n_heads = 8
    d_ff = sd16["blocks.0.fc1.weight"].shape[0]
    cfg = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
               n_heads=n_heads, d_ff=d_ff, max_pos=max_pos)
    print("config from safetensors:", cfg, flush=True)

    model = build_model(vocab_size, d_model, n_layers, n_heads, d_ff, max_pos)
    sd32 = {k: v.float() for k, v in sd16.items()}
    missing, unexpected = model.load_state_dict(sd32, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    model.eval()
    print("loaded fp32 state dict", flush=True)

    T, P = 12, 20
    ids = torch.randint(0, vocab_size, (1, T))
    pos = torch.arange(T).unsqueeze(0)
    m = torch.zeros(1, 1, T, T)
    m.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), NEG)

    pre = PrefillWrap(model)
    fp32_pre = os.path.join(ART, "model_prefill_fp32.onnx")
    torch.onnx.export(pre, (ids, pos, m), fp32_pre,
                      input_names=["input_ids", "pos_ids", "attn_mask"],
                      output_names=["logits", "present"],
                      dynamic_axes={
                          "input_ids": {1: "t_new"}, "pos_ids": {1: "t_pos"},
                          "present": {4: "p_prefill"},
                          "attn_mask": {2: "t_q", 3: "t_total"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("exported fp32 prefill", flush=True)

    dec = DecodeWrap(model)
    cache = torch.randn(n_layers, 2, 1, n_heads, P, d_model // n_heads)
    dm = torch.zeros(1, 1, 1, P + 1)
    fp32_dec = os.path.join(ART, "model_decode_fp32.onnx")
    torch.onnx.export(dec, (ids[:, -1:], pos[:, -1:], dm, cache), fp32_dec,
                      input_names=["input_ids", "pos_ids", "attn_mask", "cache"],
                      output_names=["logits", "present"],
                      dynamic_axes={
                          "input_ids": {1: "t_new"}, "pos_ids": {1: "t_pos"},
                          "present": {4: "p_out"},
                          "attn_mask": {3: "p1"}, "cache": {4: "p_in"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("exported fp32 decode", flush=True)

    q_pre = os.path.join(ART, "model_prefill_int8.onnx")
    q_dec = os.path.join(ART, "model_decode_int8.onnx")
    quantize_dynamic(fp32_pre, q_pre, weight_type=QuantType.QInt8)
    quantize_dynamic(fp32_dec, q_dec, weight_type=QuantType.QInt8)
    os.remove(fp32_pre)
    os.remove(fp32_dec)
    print("exported + quantized:", q_pre, q_dec, flush=True)

    # ---- greedy agreement check: torch vs int8 graph pipeline ----
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sp = ort.InferenceSession(q_pre, so, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(q_dec, so, providers=["CPUExecutionProvider"])
    torch_seq, graph_seq = greedy_torch(model, sp, sd, ids, n_steps=40)
    agree = sum(a == b for a, b in zip(torch_seq, graph_seq))
    print("torch seq :", torch_seq[:24], flush=True)
    print("int8  seq :", graph_seq[:24], flush=True)
    print("greedy agreement: %d/%d (%.0f%%)" % (agree, len(torch_seq), 100 * agree / len(torch_seq)), flush=True)
    if agree / len(torch_seq) < 0.8:
        print("AGREEMENT TOO LOW — refusing to ship int8 graphs", flush=True)
        sys.exit(3)

    meta = {
        "graphs": {"prefill": "model_prefill_int8.onnx", "decode": "model_decode_int8.onnx"},
        "quant": "int8 dynamic (QInt8 weights, fp32 activations)",
        "cache_layout": [n_layers, 2, 1, n_heads, "p_len", d_model // n_heads],
        "max_pos": max_pos,
        "greedy_agreement": round(agree / len(torch_seq), 4),
        "generated_with": "scripts/export_int8_v3.py",
    }
    with open(os.path.join(ART, "browser_graphs_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta written", flush=True)


if __name__ == "__main__":
    main()
