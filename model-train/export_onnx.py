# LimegemRaptor - export trained model to ONNX + int8 quantization + equivalence check
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from limescript_lm.tokenizer import Tokenizer
from limescript_lm.model import build_model

ART = os.path.join(HERE, "artifacts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seq", type=int, default=512)
    args = ap.parse_args()

    import torch
    ck = torch.load(os.path.join(ART, "ckpt.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"], cfg["max_pos"])
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck.get("step", 0)

    # fp16 weights for reference/storage
    try:
        from safetensors.torch import save_file
        sd16 = {k: v.half() for k, v in model.state_dict().items()}
        save_file(sd16, os.path.join(ART, "model_fp16.safetensors"))
        print("saved model_fp16.safetensors")
    except Exception as e:
        print("safetensors skipped:", e)
        torch.save({k: v.half() for k, v in model.state_dict().items()}, os.path.join(ART, "model_fp16.pt"))

    dummy = torch.ones((1, 8), dtype=torch.long)
    onnx_path = os.path.join(ART, "model_fp32.onnx")
    torch.onnx.export(
        model, (dummy,), onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        opset_version=14,
        do_constant_folding=True,
    )
    print("exported", onnx_path)

    # dynamic int8 quantization
    from onnxruntime.quantization import quantize_dynamic, QuantType
    q_path = os.path.join(ART, "model_int8.onnx")
    quantize_dynamic(onnx_path, q_path, weight_type=QuantType.QInt8)
    print("quantized", q_path)

    sizes = {p: os.path.getsize(os.path.join(ART, p)) // 1024 for p in ["model_fp32.onnx", "model_int8.onnx"]}
    print("sizes KB:", sizes)

    # equivalence check: greedy agreement on 3 prompts
    tok = Tokenizer.load(os.path.join(ART, "tokenizer.json"))
    import onnxruntime as ort
    sess = ort.InferenceSession(q_path, providers=["CPUExecutionProvider"])
    agree, total = 0, 0
    prompts = ["Create a 2D platformer with coins and one enemy.",
               "Make an idle clicker game with upgrades.",
               "Build a pong game."]
    V = tok.vocab
    import re as _re
    MARK = _re.compile(r'(<bos>|<eos>|<prompt>|<code>|<error>)')
    with torch.no_grad():
        for prompt in prompts:
            ids = [V["<bos>"]]
            for part in MARK.split("<prompt> " + prompt + " <code>"):
                if part in V:
                    ids.append(V[part])
                elif part:
                    ids.extend(tok.encode(part))
            ctx = list(ids)
            for _ in range(30):
                inp = np.array([ctx[-args.max_seq:]], dtype=np.int64)
                t_inp = torch.tensor(inp, dtype=torch.long)
                t_logits, _ = model(t_inp)
                t_next = int(t_logits[0, -1].argmax())
                o_logits = sess.run(None, {"input_ids": inp})[0][0, -1, :].astype(np.float32)
                o_next = int(np.argmax(o_logits))
                agree += int(t_next == o_next)
                total += 1
                if t_next == V["<eos>"]:
                    break
                ctx.append(o_next)
    print("greedy top-1 agreement torch vs int8-onnx: %d/%d = %.1f%%" % (agree, total, 100.0 * agree / total))
    meta = {"step": step, "vocab_size": cfg["vocab_size"], "params": model.num_params(),
            "max_seq": cfg["max_pos"], "quant": "int8 dynamic"}
    with open(os.path.join(ART, "export_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
