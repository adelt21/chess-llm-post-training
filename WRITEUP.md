# Write-up: Adel Tayebi (adeltayebi)

## Summary
I did not have much time for this homework: I started today (26/11), after the time bonus for submitting was
announced in today's class, and I had not worked on it before. I have no GPU, so I only explored low-compute
methods (laptop CPU, ~8 h in total). The final gain is small, but the experiments taught me a lot about where the
difficulty lies.

I first tried **Stockfish distillation + DAgger (explanation below) + a legality loss**. It trains well but does not improve play:
a 1M-parameter model without search cannot reproduce Stockfish's policy and loses part of the base model's
cautious play. Fixing legality alone did not help either. An analysis of the games then showed where the points
are: against the random player (level 0) the base model never loses but draws ~2/3 of its games, by repetition
or stalemate, with a crushing material advantage. The final model (`v7`) **keeps the base model's policy
everywhere (restricted to legal moves) and imitates Stockfish only in winning positions**, with targeted DAgger
rounds against level 0.

Result over 3 evaluation seeds (300 games per level): **level 0: 0.677 -> 0.753**, better on each seed including
the held-out one. Level 1 is slightly up and levels 2-3 slightly down, all within noise. The mean goes from 0.233
to 0.246, but on the held-out seed 3 alone `v7` is below the base model (0.245 vs 0.254), so the overall gain is
not significant: only the level-0 gain is consistent.

*Explanation DAgger* (Dataset Aggregation) addresses the main weakness of plain imitation (behaviour
cloning): a model trained only on expert games makes small mistakes, reaches positions the expert never reaches,
and its errors compound. In DAgger the model plays itself, the expert (Stockfish) labels the positions the model
actually visits, these labelled positions are added to the training data, and the model is retrained; repeating
this makes the training data match the positions the model meets at evaluation, including its own mistakes.

## Diagnosis of the base model
- Against level 0 (seed 0, 40 games): 14 wins, **26 draws (20 threefold repetitions, 6 stalemates), 0 losses**;
  23 of the 26 draws with **+15 to +39 pawns** of material advantage. The model captures everything but cannot mate.
- Against levels 1-3: almost every game lost by checkmate.
- ~3% of its moves are replaced by a random move (3 illegal attempts), mostly in long games.

## Method
**Data** (Stockfish 19, 20k nodes per move, used only at training time; labels from ply 8 on, after the book opening):
- *Stockfish games*: 20,000 games from random book openings (1.5M positions). Both sides play Stockfish's move,
  but one side plays a random move with probability p in {0.05, 0.15, 0.3, 0.6}, so that the data contains
  blunders to punish and won positions to convert. Every position is labelled with Stockfish's best move.
- *On-policy games (DAgger)*: the current model plays the provided engine with the exact evaluation procedure
  (greedy top-3 + random fallback, up to 250 plies), and Stockfish labels every position afterwards. Two rounds
  against levels 0-3 (2 x 1,500 games), then targeted rounds against level 0 only (1,500 games each).
  On-policy games are repeated x4 (levels 0-3) or x2 (level 0) in the training set.

**Target.** With q_t the frozen base model's distribution restricted to the legal moves at ply t and renormalised:

    target_t = onehot(Stockfish move)  if the side to move is up >= 8 pawns of material (loss weight 3)
             = q_t                     otherwise (loss weight 1)
    L = weighted CE(target_t, p_t) + lambda_legal * mean_t[ -log P(legal move) ]

The model keeps the base policy (minus its illegal moves) where it is good, and learns from Stockfish how to mate,
avoid stalemates and avoid repetitions where it is winning. The +8 pawns threshold and the weight 3 were chosen
once and not tuned.

**Training.** From the base model; AdamW, lr 3e-4, warm-up then cosine decay, batches of 64 whole games (one forward
pass gives a prediction at every ply), grad clip 1, lambda_legal = 1. `v7`: 2 epochs (~1,100 steps, ~10 min on CPU)
on the 20k Stockfish games + 3,000 on-policy games (x4) + 1,500 level-0 games of the previous model `v6` (x2).

**Evaluation.** Official code, 50 openings x 2 colours (100 games per level) on seeds 1 and 2 for model selection,
and seed 3, never used for any choice, as a final check. Standard error of a difference between two models' means:
~0.035 at 100 games per level, ~0.02 at 300.

## Results
Mean over seeds 1-3 (300 games per level):

| model | L0 | L1 | L2 | L3 | mean | legal 1st try | random moves |
|---|---|---|---|---|---|---|---|
| base | 0.677 | 0.138 | 0.082 | 0.033 | 0.233 | 86.0% | 2.8% |
| **`v7` (submitted)** | **0.753** | 0.158 | 0.048 | 0.023 | **0.246** | 88.1% | 2.6% |

Per seed (1 / 2 / 3): `v7` 0.246 / 0.246 / 0.245, base 0.233 / 0.211 / 0.254. **On seed 3 alone `v7` is below
the base model.** At level 0, `v7` is better on every seed: 0.775 / 0.730 / 0.755 vs 0.665 / 0.665 / 0.700.
Differences per level over 3 seeds: L0 +0.076, L1 +0.020, L2 -0.034, L3 -0.010; only L0 is clearly beyond noise
(L2 is about 1.5 standard errors down). The README reports 0.256 for the provided baseline (`onpolicy_legality.py`),
but on seed 0, with a GPU and 20 cores; I did not rerun it on my seeds, so this is not a direct comparison
(the base model scored 0.225 on seed 0 with 20 openings).

## Experiments, in order
Mean score, seed 1 / seed 2 (100 games per level each).

| # | model | what changed | score |
|---|---|---|---|
| 1 | `safe_r0_1ep` | Stockfish CE + legality, 1 epoch (submitted early as a safety net) | 0.232 / 0.237 |
| 2 | `r0_8ep` | same, 8 epochs: training loss much better (CE 2.92 -> 2.56), play worse | 0.212 / - |
| 3 | `v2` | Stockfish games only, 3 epochs (ablation) | 0.212 / - |
| 4 | `v3` | + on-policy games x4, 3 epochs | 0.233 / 0.232 |
| 5 | `v4`, `v5` | target = base policy restricted to legal moves (+ 0 / 30% Stockfish) | 0.209 / -, 0.225 / 0.224 |
| 6 | `v6` | Stockfish target only in winning positions (>= +8 pawns), base policy elsewhere | 0.229 / 0.236 |
| 7 | **`v7`** | **+ 1 DAgger round against level 0** | **0.246 / 0.246** |
| 8 | `v8` | + 2nd level-0 round, lambda_legal = 2 | 0.221 / 0.254 |
| 9 | `soup67`, `soup78` | weight averages of `v6`+`v7` and `v7`+`v8` | 0.247 / 0.234, 0.240 / 0.242 |

What I learned along the way:
- **More training on Stockfish's moves made play worse** (2 -> 3 -> 4). The loss shows memorisation (it drops at the
  start of each epoch), and the model only matches Stockfish's move ~33% of the time: it loses the base model's
  cautious play without gaining Stockfish's, whose moves rely on calculation.
- **Legality is not the bottleneck** (5): random moves went down from 2.9% to 1.5%, with no change in score.
- **The points are in level-0 conversions** (diagnosis above). Targeting them (6) gave the first visible effect,
  at level 0 only (45 wins / 55 draws vs 33 / 67 for the base on seed 1), and one targeted DAgger round (7) improved
  it further. A second round (8) and weight averaging (9) gave no further gain.
- **The evaluation noise is as large as the effects**: the base model alone scores 0.233 / 0.211 / 0.254 on seeds
  1 / 2 / 3. About ten models were compared on seeds 1-2, so I fixed the selection rule in advance and checked the
  final candidates on the held-out seed 3: `v7` 0.245, `soup78` 0.240, **base 0.254**. This check confirms the
  level-0 gain (0.755 vs 0.700) but not the gain on the mean score.

## What did not work / not done
- Plain Stockfish distillation, many epochs, fixing legality alone, a 3rd DAgger round, weight averaging: see above.
- RL on game outcomes (REINFORCE/GRPO): not tried. With a few hours of CPU, one reward per ~100-ply game is far too
  sparse compared with per-move supervision.
- Soft targets (Stockfish MultiPV) and Lichess replay: not done, for lack of time.
- Freezing the first layers: considered, not tested (legality was not the bottleneck).
- Next steps: apply the same targeted idea to levels 1-3 (Stockfish targets only where the base model's move loses
  material); evaluate on many more games; and, since both models play the same openings and the game is
  deterministic, use a paired game-by-game comparison (much more powerful than comparing means). I did not save
  the evaluation games, so this was not done.

## Use of AI tools
Claude helped me read the provided code, design and adjust the approach, write the training scripts
(`train_sf.py`, `soup.py`) and draft this write-up. I ran all experiments on my machine, monitored them and chose
the settings and the final model.
