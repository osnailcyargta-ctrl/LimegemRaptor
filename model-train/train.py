# LimegemRaptor - CPU-friendly trainer with time-budget chunking and resume
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from limescript_lm.model import build_model
from limescript_lm.tokenizer import Tokenizer

ART = os.path.join(HERE, "artifacts")


def get_batch(data, rng, batch, seq):
    ix = rng.integers(0, len(data) - seq - 1, size=batch)
    x = np.stack([data[i:i + seq] for i in ix])
    y = np.stack([data[i + 1:i + seq + 1] for i in ix])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-budget", type=int, default=540, help="seconds of training before saving+exit")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=2600)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=ART)
    args = ap.parse_args()

    torch.manual_seed(1337)
    torch.set_num_threads(max(1, os.cpu_count() - 0))
    meta = json.load(open(os.path.join(ART, "corpus_meta.json")))
    tok = Tokenizer.load(os.path.join(ART, "tokenizer.json"))
    train = np.fromfile(os.path.join(ART, "train.bin"), dtype=np.int32)
    val = np.fromfile(os.path.join(ART, "val.bin"), dtype=np.int32)

    model = build_model(tok.vocab_size)
    nparams = model.num_params()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    step, loss_hist, rng_state = 0, [], None
    rng = np.random.default_rng(2026)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        loss_hist = ck.get("loss_hist", [])
        rng_state = ck.get("rng")
        if rng_state:
            rng.bit_generator.state = rng_state
        print("resumed at step %d" % step, flush=True)
    print("params: %d (%.1fM)" % (nparams, nparams / 1e6), flush=True)
    assert nparams >= 10_000_000, "model below 10M hard minimum"

    log_path = os.path.join(args.out, "train_log.jsonl")
    logf = open(log_path, "a")
    t0 = time.time()
    deadline = t0 + args.time_budget
    model.train()
    running = []
    while step < args.max_steps:
        if time.time() > deadline:
            break
        lr = args.lr
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            p = (step - args.warmup) / max(1, args.max_steps - args.warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(3.14159 * min(p, 1.0))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, rng, args.batch, args.seq)
        logits, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(loss.item())
        if step % 10 == 0:
            rec = {"step": step, "loss": round(sum(running) / len(running), 4), "lr": round(lr, 6),
                   "tok_s": int(args.batch * args.seq * 10 / (time.time() - t0 + 1e-9))}
            loss_hist.append(rec)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            running = []
            t_chk = time.time()
            if step % 100 == 0:
                model.eval()
                with torch.no_grad():
                    vx, vy = get_batch(val, rng, 4, args.seq)
                    _, vloss = model(vx, vy)
                model.train()
                logf.write(json.dumps({"step": step, "val_loss": round(vloss.item(), 4)}) + "\n")
                logf.flush()
    os.makedirs(args.out, exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "loss_hist": loss_hist, "rng": rng.bit_generator.state,
                "config": {"vocab_size": tok.vocab_size, "d_model": 448, "n_layers": 8,
                           "n_heads": 8, "d_ff": 1792, "max_pos": 512}}, ckpt_path)
    print("saved ckpt at step %d" % step, flush=True)


import math

if __name__ == "__main__":
    main()
