#!/usr/bin/env python3
"""Average the weights of several ChessGPT models (all fine-tuned from the same base model).

    uv run soup.py --models work/v6 work/v7 work/safe_r0_1ep --out work/soup
    uv run soup.py --models work/v6 work/v7 --weights 0.5 0.5 --out work/soup67
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chess_hw import load_model, save_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    w = args.weights or [1.0] * len(args.models)
    assert len(w) == len(args.models)
    w = [x / sum(w) for x in w]
    models = [load_model(m) for m in args.models]
    soup = models[0]
    sds = [m.state_dict() for m in models]
    avg = {k: sum(wi * sd[k] for wi, sd in zip(w, sds)) for k in sds[0]}
    soup.load_state_dict(avg)
    print("saved", save_model(soup, args.out), "weights", dict(zip(args.models, [round(x, 3) for x in w])))


if __name__ == "__main__":
    main()
