# Post-Training a Small Chess Language Model

*MVA (ENS Paris-Saclay), Large Language Models course, 2026–27 — homework*

A GPT-style model (946,816 parameters, 4 layers) pre-trained on Lichess games predicts the next move from the move sequence. The task: post-train it so that it plays better chess, under a fixed inference procedure (one forward pass, top-3 legal check, otherwise a random move). Only the weights are submitted. I worked on a laptop CPU, without GPU.

## Approach
- **Stockfish distillation + DAgger + legality loss:** 20,000 Stockfish games with injected blunders (1.5M labelled positions), plus on-policy games played by the model against the evaluation engine and labelled afterwards by Stockfish.
- **Diagnosis:** against the weakest opponent, the base model never loses but draws two thirds of its games by repetition or stalemate with a crushing material advantage.
- **Final method (`v7`):** keep the base model's policy (restricted to legal moves) everywhere, and imitate Stockfish only in winning positions (≥ +8 pawns), with a targeted DAgger round against level 0.
- **Evaluation:** official code, 3 seeds × 100 games per level, one seed held out for the final check.

## Results (300 games per level)

| Model | L0 | L1 | L2 | L3 | Mean |
|---|---|---|---|---|---|
| Base | 0.677 | 0.138 | 0.082 | 0.033 | 0.233 |
| **`v7`** | **0.753** | 0.158 | 0.048 | 0.023 | **0.246** |

The level-0 gain is consistent on every seed; the gain on the mean score is within noise. The full analysis, the ablations (9 models) and what did not work are in [WRITEUP.md](WRITEUP.md).

## Files
- `train_sf.py` — data generation (Stockfish and on-policy games), training and evaluation loop
- `soup.py` — weight averaging of fine-tuned models
- `model_v7/` — final weights
- `WRITEUP.md` — detailed report

## Running
The scripts need the course repository (model, tokenizer, engine and evaluation code), available at
https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training. Copy `train_sf.py` and `soup.py` into it, install
[Stockfish](https://stockfishchess.org/) and run, for example:
```bash
uv run train_sf.py eval --model model_v7 --seed 1
```

## Stack
Python, PyTorch, python-chess, Stockfish

## Author
Adel Tayebi — MVA (ENS Paris-Saclay) & École des Mines de Nancy
