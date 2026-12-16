# LimegemRaptor - export fp16 browser inference graphs (prefill + KV-cache decode).
#
# Why fp16 instead of int8: the 20.8M model's generation validity collapses under
# int8 dynamic quantization (greedy trajectories diverge -> unparseable code),
# while the fp32 torch model passes E2E 5/5 (see docs/E2E_REPORT.md). fp16 keeps
# graph I/O fp32 (KV cache stays fp32, worker code unchanged) and halves weights.
#
# Loads weights from model_fp16.safetensors (ckpt.pt is not shipped in git).
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from limescript_lm.model import build_model
from scripts.export_browser_graphs import PrefillWrap, DecodeWrap, NEG

ART = os.path.join(HERE, "artifacts")
OUT = os.environ.get("FP16_OUT", os.path.join(ART, "fp16"))

from safetensors.torch import load_file


def main():
    sd16 = load_file(os.path.join(ART, "model_fp16.safetensors"))
    vocab_size, d_model = sd16["tok_emb.weight"].shape
    max_pos, _ = sd16["pos_emb.weight"].shape
    n_layers = sum(1 for k in sd16 if k.endswith(".ln1.weight") and k.startswith("blocks."))
    n_heads = 8  # verified by cache layout [8,2,1,8,p,56] in browser_graphs_meta.json
    d_ff = sd16["blocks.0.fc1.weight"].shape[0]
    cfg = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
               n_heads=n_heads, d_ff=d_ff, max_pos=max_pos)
    print("config from safetensors:", cfg)

    model = build_model(vocab_size, d_model, n_layers, n_heads, d_ff, max_pos)
    sd32 = {k: v.float() for k, v in sd16.items()}
    missing, unexpected = model.load_state_dict(sd32, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    # buffers like causal masks are registered in the model, not in state_dict
    model.eval()
    print("loaded fp32 state dict (missing buffers are model-registered):", missing[:3] if missing else "none")

    os.makedirs(OUT, exist_ok=True)
    T, P = 12, 20
    pre = PrefillWrap(model)
    ids = torch.randint(0, vocab_size, (1, T))
    pos = torch.arange(T).unsqueeze(0)
    m = torch.zeros(1, 1, T, T)
    m.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), NEG)
    fp32_pre = os.path.join(OUT, "model_prefill_fp32.onnx")
    torch.onnx.export(pre, (ids, pos, m), fp32_pre,
                      input_names=["input_ids", "pos_ids", "attn_mask"],
                      output_names=["logits", "present"],
                      dynamic_axes={
                          "input_ids": {1: "t_new"}, "pos_ids": {1: "t_pos"},
                          "present": {4: "p_prefill"},
                          "attn_mask": {2: "t_q", 3: "t_total"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("exported fp32 prefill")

    dec = DecodeWrap(model)
    cache = torch.randn(n_layers, 2, 1, n_heads, P, d_model // n_heads)
    dm = torch.zeros(1, 1, 1, P + 1)
    fp32_dec = os.path.join(OUT, "model_decode_fp32.onnx")
    torch.onnx.export(dec, (ids[:, -1:], pos[:, -1:], dm, cache), fp32_dec,
                      input_names=["input_ids", "pos_ids", "attn_mask", "cache"],
                      output_names=["logits", "present"],
                      dynamic_axes={
                          "input_ids": {1: "t_new"}, "pos_ids": {1: "t_pos"},
                          "present": {4: "p_out"},
                          "attn_mask": {3: "p1"}, "cache": {4: "p_in"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("exported fp32 decode")

    # ---- fp16 conversion, keeping graph I/O fp32 so the worker needs no change ----
    from onnxconverter_common import float16
    import onnx
    for src, dst in ((fp32_pre, os.path.join(OUT, "model_prefill_fp16.onnx")),
                     (fp32_dec, os.path.join(OUT, "model_decode_fp16.onnx"))):
        g = onnx.load(src)
        g16 = float16.convert_float_to_float16(g, keep_io_types=True)
        onnx.save(g16, dst)
        print("fp16:", dst, os.path.getsize(dst) // 1048576, "MB")

    # ---- equivalence check: torch greedy vs fp16 graphs (prefill+decode loop) ----
    import onnxruntime as ort
    sess_p = ort.InferenceSession(os.path.join(OUT, "model_prefill_fp16.onnx"), providers=["CPUExecutionProvider"])
    sess_d = ort.InferenceSession(os.path.join(OUT, "model_decode_fp16.onnx"), providers=["CPUExecutionProvider"])
    L, H, DH = n_layers, n_heads, d_model // n_heads

    def torch_greedy(ids_list, n_new):
        with torch.no_grad():
            seq = list(ids_list)
            for _ in range(n_new):
                out = model(torch.tensor([seq]))
                logits = out[0] if isinstance(out, tuple) else out
                nxt = int(logits[0, 0].argmax()) if logits.dim() == 3 else int(logits[0].argmax())
                seq.append(nxt)
        return seq

    def graph_greedy(ids_list, n_new):
        T0 = len(ids_list)
        mask = np.zeros((1, 1, T0, T0), np.float32)
        tri = np.triu_indices(T0, k=1)
        mask[0, 0][tri] = -1e9
        r = sess_p.run(None, {
            "input_ids": np.array([ids_list], np.int64),
            "pos_ids": np.tile(np.arange(T0), (1, 1)).astype(np.int64),
            "attn_mask": mask,
        })
        logits, cache = r[0], r[1]
        seq = list(ids_list)
        nxt = int(np.argmax(logits[0, -1]))
        seq.append(nxt)
        for step in range(n_new - 1):
            P = cache.shape[4]
            m1 = np.zeros((1, 1, 1, P + 1), np.float32)
            r = sess_d.run(None, {
                "input_ids": np.array([[seq[-1]]], np.int64),
                "pos_ids": np.array([[P]], np.int64),
                "attn_mask": m1,
                "cache": cache,
            })
            logits, cache = r[0], r[1]
            nxt = int(np.argmax(logits[0, -1]))
            seq.append(nxt)
        return seq

    torch.manual_seed(7)
    probe = list(torch.randint(0, vocab_size, (14,)).numpy())
    tg = torch_greedy(probe, 30)
    gg = graph_greedy(probe, 30)
    agree = sum(1 for a, b in zip(tg, gg) if a == b)
    print(f"greedy agreement torch-fp32 vs onnx-fp16: {agree}/{len(tg)} tokens")

    meta = {
        "prefill": os.path.join(OUT, "model_prefill_fp16.onnx"),
        "decode": os.path.join(OUT, "model_decode_fp16.onnx"),
        "cache_layout": [n_layers, 2, 1, n_heads, "p_out", DH],
        "dtype": "fp16 weights, fp32 io",
        "agreement_torch32_vs_onnx16": f"{agree}/{len(tg)}",
        "config": cfg,
    }
    with open(os.path.join(OUT, "fp16_graphs_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta written")


if __name__ == "__main__":
    main()
