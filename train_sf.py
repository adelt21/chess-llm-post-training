#!/usr/bin/env python3
"""Stockfish distillation + DAgger + legality loss for the chess post-training homework.

Data kinds (each game stores token ids, the legal-move set at every ply, and a Stockfish
label at every ply >= 8):
  sf      Stockfish-vs-Stockfish games from book openings, with random blunders injected
          (one side blunders more) so the data contains positions to punish / convert.
  policy  the current model vs the provided engine (levels 0-3): on-policy positions (DAgger),
          up to 250 plies, so the model also learns legality in long games.

Loss on every game:  CE(Stockfish move) at labelled plies  +  lam_legal * -log P(legal) at every ply.

Commands (Windows: run from the repo root with `uv run train_sf.py ...`):
  gen    --kind sf|policy --model DIR --games N --out data/x.pkl
  train  --init DIR --data data/*.pkl --out models/x --epochs E
  run    full loop: sf data + rounds of (policy data -> train -> eval)
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import pickle
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chess_hw import ChessTokenizer, load_model, save_model  # noqa: E402
from chess_hw.engine import Engine  # noqa: E402
from chess_hw.match import load_openings, evaluate_vs_engine  # noqa: E402
from chess_hw.play import ModelPlayer  # noqa: E402

TOK = ChessTokenizer()
V = TOK.vocab_size
DEFAULT_SF = os.path.expandvars(
    r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Stockfish.Stockfish_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\stockfish\stockfish-windows-x86-64-universal.exe")
MAX_PLIES = 250
OPP_LEVELS = [0, 1, 1, 2, 2, 2, 3, 3]  # sampling distribution of engine levels for policy games

# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------
_W = {}


def _init_worker(model_path, sf_path, sf_nodes):
    torch.set_num_threads(1)
    _W["player"] = ModelPlayer(load_model(model_path)) if model_path else None
    _W["nodes"] = sf_nodes
    if sf_path and sf_path.lower() != "none":
        eng = chess.engine.SimpleEngine.popen_uci([sf_path])
        eng.configure({"Threads": 1, "Hash": 16})
        _W["sf"] = eng
    else:  # testing fallback without Stockfish
        _W["sf"] = None
        _W["fake"] = Engine(2)


def _label(board: chess.Board) -> chess.Move:
    if _W["sf"] is not None:
        return _W["sf"].play(board, chess.engine.Limit(nodes=_W["nodes"])).move
    return _W["fake"].best_move(board)


def _record(moves, labels):
    """Build (ids int16, legal list of int16 arrays, labels int16) by replaying moves."""
    b = chess.Board()
    legal = []
    for u in moves:
        legal.append(np.array([TOK.token_to_id[b.uci(m)] for m in b.legal_moves], dtype=np.int16))
        b.push_uci(u)
    return (np.array(TOK.encode(moves), dtype=np.int16), legal, np.array(labels, dtype=np.int16))


def _sorted_legal(board):
    return sorted(board.legal_moves, key=lambda m: m.uci())


def gen_game(task):
    kind, gi, seed, opp_levels = task
    rng = random.Random(f"{kind}-{seed}-{gi}")
    board = chess.Board()
    for u in rng.choice(load_openings()):
        board.push_uci(u)
    labels = [-1] * board.ply()
    if kind == "sf":
        weak = rng.choice([chess.WHITE, chess.BLACK])
        p_weak = rng.choice([0.05, 0.15, 0.3, 0.6])
        p_strong = 0.03
    else:
        color = rng.random() < 0.5
        opp = Engine(rng.choice(opp_levels), seed=rng.randrange(10**9))
    while board.outcome(claim_draw=True) is None and board.ply() < MAX_PLIES:
        best = _label(board)
        labels.append(TOK.token_to_id[board.uci(best)])
        if kind == "sf":
            p = p_weak if board.turn == weak else p_strong
            mv = rng.choice(_sorted_legal(board)) if rng.random() < p else best
        elif board.turn == color:
            mv = _W["player"].choose(board).move or rng.choice(_sorted_legal(board))
        else:
            mv = opp.best_move(board)
        board.push(mv)
    return _record([m.uci() for m in board.move_stack], labels)


def generate(kind, model_path, n_games, seed, workers, sf_path, sf_nodes, save_path=None, opp_levels=None):
    """If save_path is given, partial results are saved every 25% (a crash / Ctrl-C keeps them)."""
    t = time.time()
    tasks = [(kind, g, seed, list(opp_levels or OPP_LEVELS)) for g in range(n_games)]
    out = []
    with get_context("spawn").Pool(workers, initializer=_init_worker,
                                   initargs=(str(model_path) if model_path else None, sf_path, sf_nodes)) as pool:
        for i, g in enumerate(pool.imap_unordered(gen_game, tasks, chunksize=2)):
            out.append(g)
            if (i + 1) % max(1, n_games // 20) == 0:
                el = time.time() - t
                print(f"  [{kind}] {i + 1}/{n_games} games, {el:.0f}s, eta {el / (i + 1) * (n_games - i - 1):.0f}s",
                      flush=True)
            if save_path and (i + 1) % max(1, n_games // 4) == 0 and i + 1 < n_games:
                dump(out, save_path)
    plies = sum(len(g[0]) - 1 for g in out)
    print(f"generated {len(out)} {kind} games, {plies} plies in {time.time() - t:.0f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

_PV = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_adv(ids):
    """Material balance (in pawns) from the side-to-move's point of view, before each move of the game."""
    b = chess.Board()
    moves = TOK.decode(ids)
    out = np.zeros(len(moves), dtype=np.int8)
    for t, u in enumerate(moves):
        d = 0
        for pt, v in _PV.items():
            d += v * (chess.popcount(b.pieces_mask(pt, chess.WHITE)) - chess.popcount(b.pieces_mask(pt, chess.BLACK)))
        out[t] = max(-127, min(127, d if b.turn == chess.WHITE else -d))
        b.push_uci(u)
    return out


def add_material(games):
    t = time.time()
    cache = {}
    out = []
    for g in games:
        k = id(g[0])
        if k not in cache:  # repeated games (x4) share the same arrays
            cache[k] = material_adv(g[0])
        out.append((g[0], g[1], g[2], cache[k]))
    print(f"  material computed in {time.time() - t:.0f}s", flush=True)
    return out


def make_batch(games):
    T = max(len(g[0]) for g in games) - 1
    B = len(games)
    x = torch.zeros(B, T, dtype=torch.long)
    valid = torch.zeros(B, T, dtype=torch.bool)
    lab = torch.full((B, T), -100, dtype=torch.long)
    adv = torch.zeros(B, T, dtype=torch.long)
    rows, cols = [], []
    for i, g in enumerate(games):
        ids, legal, labels = g[0], g[1], g[2]
        if len(g) > 3:
            adv[i, :len(ids) - 1] = torch.from_numpy(g[3].astype(np.int64))
        n = len(ids) - 1
        x[i, :n] = torch.from_numpy(ids[:-1].astype(np.int64))
        valid[i, :n] = True
        lb = torch.from_numpy(labels.astype(np.int64))
        lab[i, :n] = torch.where(lb >= 0, lb, torch.full_like(lb, -100))
        for t in range(n):
            rows.append(np.full(len(legal[t]), i * T + t, dtype=np.int64))
            cols.append(legal[t].astype(np.int64))
    mask = torch.zeros(B * T, V, dtype=torch.bool)
    mask[torch.from_numpy(np.concatenate(rows)), torch.from_numpy(np.concatenate(cols))] = True
    return x, mask.view(B, T, V), valid, lab, adv


def batches(games, bs, rng):
    """Length-bucketed shuffled batches (less padding)."""
    idx = list(range(len(games)))
    rng.shuffle(idx)
    chunk = bs * 50
    out = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(games[i][0]))
        out += [part[j:j + bs] for j in range(0, len(part), bs)]
    rng.shuffle(out)
    return out


def train(model, games, epochs, lr, bs, lam_legal, dev, seed=0, ref=None, alpha=1.0,
          win_thresh=None, alpha_win=1.0, w_win=1.0):
    """ref=None: CE on the Stockfish move. ref=model: soft target = (1-alpha) * ref distribution restricted to
    legal moves (renormalised) + alpha * one-hot(Stockfish move) where a label exists."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    n_steps = epochs * math.ceil(len(games) / bs)
    warm = min(200, n_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps)))))
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        st = np.zeros(4)
        nb = 0
        for bi in batches(games, bs, rng):
            x, mask, valid, lab, adv = make_batch([games[i] for i in bi])
            x, mask, valid, lab, adv = x.to(dev), mask.to(dev), valid.to(dev), lab.to(dev), adv.to(dev)
            logits = model(x).float()
            logp = F.log_softmax(logits, -1)
            legal_mass = torch.logsumexp(logp.masked_fill(~mask, -1e9), -1)
            l_legal = -(legal_mass * valid).sum() / valid.sum()
            if ref is None:
                l_ce = F.cross_entropy(logits.reshape(-1, V), lab.reshape(-1), ignore_index=-100)
            else:
                with torch.no_grad():
                    tgt = torch.softmax(ref(x).float().masked_fill(~mask, -1e9), -1)
                    has = lab >= 0
                    a = torch.full(lab.shape, alpha, device=dev)
                    w = valid.float()
                    if win_thresh is not None:
                        win = (adv >= win_thresh) & has
                        a = torch.where(win, torch.full_like(a, alpha_win), a)
                        w = w * (1 + (w_win - 1) * win.float())
                        n_win = win.sum().item()
                    a = a * has.float()
                    oh = F.one_hot(lab.clamp(min=0), V).float()
                    tgt = (1 - a).unsqueeze(-1) * tgt + a.unsqueeze(-1) * oh
                l_ce = -((tgt * logp).sum(-1) * w).sum() / w.sum()
            loss = l_ce + lam_legal * l_legal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                m = lab >= 0
                acc = (logits.argmax(-1)[m] == lab[m]).float().mean().item()
                top1_legal = mask.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)[valid].float().mean().item()
            st += [l_ce.item(), l_legal.item(), acc, top1_legal]
            nb += 1
            if step % 100 == 0:
                print(f"    step {step}/{n_steps} ce {st[0] / nb:.3f} legal {st[1] / nb:.4f} "
                      f"acc {st[2] / nb:.3f} top1-legal {st[3] / nb:.4f} ({time.time() - t0:.0f}s)", flush=True)
        print(f"  epoch {ep}: ce {st[0] / nb:.3f} legal {st[1] / nb:.4f} acc {st[2] / nb:.3f} "
              f"top1-legal {st[3] / nb:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()


def load_data(patterns):
    """Each pattern may end with @k to repeat its games k times (e.g. data/policy_r*.pkl@4)."""
    games = []
    for p in patterns:
        rep = 1
        if "@" in p:
            p, rep = p.rsplit("@", 1)
            rep = int(rep)
        for f in sorted(glob.glob(p)):
            with open(f, "rb") as fh:
                g = pickle.load(fh)
            print(f"  loaded {len(g)} games from {f} (x{rep})")
            games += g * rep
    return games


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def quick_eval(model_dir, workers, n_openings, seed):
    s = evaluate_vs_engine(str(model_dir), [0, 1, 2, 3], n_openings, seed, workers, progress=False)
    lv = " ".join(f"L{k}={d['score']:.3f}" for k, d in s["per_level"].items())
    print(f"  EVAL {model_dir}: mean {s['mean_score']:.3f} | {lv} | legal1 {s['legal_first_try']:.3f} "
          f"rand {s['random_move_rate']:.4f}", flush=True)
    return s


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train", "run", "eval"])
    ap.add_argument("--kind", default="sf", choices=["sf", "policy"])
    ap.add_argument("--model", default="base_model")
    ap.add_argument("--init", default="base_model")
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--out", default="work/run")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--sf_games", type=int, default=6000, help="run: number of SF games generated first")
    ap.add_argument("--pol_games", type=int, default=2000, help="run: policy games per round")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sf", default=DEFAULT_SF, help="path to stockfish binary ('none' = test with provided engine)")
    ap.add_argument("--sf_nodes", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lam_legal", type=float, default=1.0)
    ap.add_argument("--eval_openings", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pol_repeat", type=int, default=1, help="run: repeat policy games k times in the training data")
    ap.add_argument("--start_round", type=int, default=0,
                    help="run: rounds < start_round only load their policy data (no training); start from --init")
    ap.add_argument("--n_openings", type=int, default=50)
    ap.add_argument("--ref", default=None, help="train: reference model for the legal-projected soft target")
    ap.add_argument("--alpha", type=float, default=1.0, help="train with --ref: weight of the Stockfish one-hot")
    ap.add_argument("--win_thresh", type=int, default=None,
                    help="train with --ref: positions where side to move is up >= this many pawns use --alpha_win")
    ap.add_argument("--alpha_win", type=float, default=1.0)
    ap.add_argument("--w_win", type=float, default=1.0, help="loss weight of the winning positions")
    ap.add_argument("--opp_levels", type=int, nargs="+", default=None, help="gen policy: engine levels to sample from")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out)

    if args.cmd == "gen":
        g = generate(args.kind, args.model if args.kind == "policy" else None, args.games, args.seed,
                     args.workers, args.sf, args.sf_nodes, save_path=args.out, opp_levels=args.opp_levels)
        dump(g, args.out)
    elif args.cmd == "eval":
        quick_eval(args.model, args.workers, args.n_openings, args.seed)
    elif args.cmd == "train":
        games = load_data(args.data)
        model = load_model(args.init, device=dev)
        ref = load_model(args.ref, device=dev) if args.ref else None
        if ref is not None:
            for p_ in ref.parameters():
                p_.requires_grad_(False)
        if args.win_thresh is not None:
            games = add_material(games)
        train(model, games, args.epochs, args.lr, args.bs, args.lam_legal, dev, args.seed, ref=ref, alpha=args.alpha,
              win_thresh=args.win_thresh, alpha_win=args.alpha_win, w_win=args.w_win)
        save_model(model, out)
        print(f"saved {out}")
    else:  # run
        data_dir = out / "data"
        sf_file = data_dir / "sf.pkl"
        if sf_file.exists():
            games = load_data([str(sf_file)])
        else:
            games = generate("sf", None, args.sf_games, args.seed, args.workers, args.sf, args.sf_nodes)
            dump(games, sf_file)
        cur = Path(args.init)
        model = load_model(cur, device=dev)
        for r in range(args.rounds):
            pf = data_dir / f"policy_r{r}.pkl"
            if pf.exists():
                pol = load_data([str(pf)])
            else:
                pol = generate("policy", cur, args.pol_games, args.seed * 100 + r, args.workers, args.sf, args.sf_nodes,
                               save_path=pf)
                dump(pol, pf)
            games += pol * args.pol_repeat
            if r < args.start_round:
                print(f"round {r}: data only (start_round={args.start_round})", flush=True)
                continue
            print(f"round {r}: training on {len(games)} games", flush=True)
            t = time.time()
            train(model, games, args.epochs, args.lr, args.bs, args.lam_legal, dev, seed=r)
            cur = save_model(model, out / f"round{r}").parent
            print(f"round {r}: trained in {time.time() - t:.0f}s -> {cur}", flush=True)
            quick_eval(cur, args.workers, args.eval_openings, seed=1)


if __name__ == "__main__":
    main()
