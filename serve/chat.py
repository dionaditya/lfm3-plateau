"""Interactive terminal chat for LFM3-1.7B + Plateau RNN + LoRA (Mac / CPU / CUDA).

Usage:
  python chat.py                       # interactive
  python chat.py -m "..." --max-tokens 512
"""
import argparse

from engine import Lfm3Engine
from loader import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--system", default=None, help="optional system prompt")
    ap.add_argument("-m", "--message", default=None, help="one-shot prompt (no REPL)")
    ap.add_argument("--max-tokens", type=int, default=None, help="generation cap; default fills the remaining window")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    tok, model, device = load_model()
    engine = Lfm3Engine(tok, model, device)
    print(f"device={device} context_window={engine.context_window} temperature={args.temperature} top_p={args.top_p}")
    print("commands: /clear  /exit\n", flush=True)

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    def ask(text):
        messages.append({"role": "user", "content": text})
        out = engine.chat(messages, max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p)
        messages.append({"role": "assistant", "content": out["text"]})
        print(out["text"])
        print(f"[{out['prompt_tokens']} prompt + {out['completion_tokens']} new tokens, {out['elapsed_s']}s, {out['tokens_per_s']} tok/s, {out['finish_reason']}]\n", flush=True)

    if args.message is not None:
        ask(args.message)
        return
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit", ":q"):
            break
        if line == "/clear":
            messages = [m for m in messages if m["role"] == "system"]
            print("history cleared\n")
            continue
        ask(line)


if __name__ == "__main__":
    main()
