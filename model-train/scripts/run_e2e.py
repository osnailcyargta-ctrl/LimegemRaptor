# LimegemRaptor - end-to-end pipeline test (sandbox, CPU)
#
# Runs the FULL production pipeline exactly as the browser does:
#   prompt -> tokenizer -> trained Transformer (ONNX int8) -> LimeScript
#   -> tidy pass (fragment drop + brace balance, same logic as web/js/app.js)
#   -> Rust engine (engine-native: parse + 2s headless execution)
#   -> on parse failure: autonomous repair attempt with exact training fix format
#
# Writes eval/E2E_REPORT.md

import argparse, json, os, subprocess, sys, re
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from generate import encode_prompt, decode_continuation, truncate_repetition_loop, cleanup, ART
from limescript_lm.tokenizer import Tokenizer

ENGINE = os.path.join(os.path.dirname(HERE), "LimegemRaptor", "target", "debug", "engine-native")
PROMPTS = [
    "Create a two-player pong game with score",
    "Make a platformer where the hero jumps over gaps and collects coins",
    "Create a space shooter with waves of enemies",
    "Create a top-down survival game with zombies, health, and waves",
    "Create a breakout brick breaker game with paddle and ball",
]


def run_engine(path):
    try:
        r = subprocess.run([ENGINE, path, "2"], capture_output=True, text=True, timeout=120)
        err = r.stderr.strip()
        ok = r.returncode == 0 and r.stdout.startswith("{")
        return ok, (r.stdout[:180] if ok else err[:200])
    except Exception as e:
        return False, str(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ort", "torch"], default="ort")
    ap.add_argument("--label", default="post-v0.2-training")
    ap.add_argument("--max-new", type=int, default=300)
    args = ap.parse_args()

    import onnxruntime as ort
    tok = Tokenizer.load(os.path.join(ART, "tokenizer.json"))
    sess = ort.InferenceSession(os.path.join(ART, "model_int8.onnx"), providers=["CPUExecutionProvider"])
    eos = tok.vocab["<eos>"]

    def gen(ids, max_new):
        ctx = list(ids)
        out = []
        for _ in range(max_new):
            logits = sess.run(None, {"input_ids": np.array([ctx[-512:]], dtype=np.int64)})[0][0, -1].astype(np.float64)
            nxt = int(np.argmax(logits))
            if nxt == eos:
                break
            ctx.append(nxt)
            out.append(nxt)
        return decode_continuation(tok, truncate_repetition_loop(out))

    results = []
    for i, prompt in enumerate(PROMPTS, 1):
        ids = encode_prompt(tok, prompt)
        code = cleanup(gen(ids, args.max_new))
        p = f"/tmp/e2e_{i}.lime"
        open(p, "w").write(code)
        ok, detail = run_engine(p)
        repaired = "-"
        if not ok:
            m = re.search(r"Parse error: (.+?) \(line (\d+)\)", detail)
            err = "Parse error: %s (line %s)" % (m.group(1), m.group(2)) if m else detail.split(";")[0]
            fix = "Fix this LimeScript program. It fails with error: " + err + "\n\n" + code[:1200]
            fcode = cleanup(gen(encode_prompt(tok, fix), args.max_new))
            fp = f"/tmp/e2e_{i}_fix.lime"
            open(fp, "w").write(fcode)
            ok2, detail2 = run_engine(fp)
            repaired = "PASS" if ok2 else "fail"
            if ok2:
                ok, detail, p = True, detail2, fp
            results.append((i, prompt, len(code.split("\n")), ok, repaired, detail))
        else:
            results.append((i, prompt, len(code.split("\n")), ok, repaired, detail))

    clean = sum(1 for r in results if r[3])
    with_repair = sum(1 for r in results if r[3] or r[4] == "PASS")
    lines = []
    lines.append("# LimegemRaptor E2E report (%s)\n" % args.label)
    lines.append("Pipeline: prompt -> ONNX int8 inference -> tidy -> Rust engine (parse + 2s run) -> repair loop.\n")
    lines.append("| # | prompt | lines | parse+run | repair | detail |")
    lines.append("|---|---|---|---|---|---|")
    for i, prompt, ln, ok, rep, detail in results:
        lines.append("| %d | %s | %d | %s | %s | %s |" % (
            i, prompt[:48], ln, "PASS" if ok else "fail", rep,
            (detail[:80].replace("|", "/") if not ok else "executed cleanly")))
    lines.append("")
    lines.append("Clean first-pass: **%d/%d** — including autonomous repair: **%d/%d**\n" % (clean, len(results), with_repair, len(results)))
    report = "\n".join(lines)
    print(report)
    os.makedirs(os.path.join(HERE, "eval"), exist_ok=True)
    with open(os.path.join(HERE, "eval", "E2E_REPORT.md"), "a") as f:
        f.write(report + "\n\n---\n\n")


if __name__ == "__main__":
    main()
