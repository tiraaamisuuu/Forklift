# Experiments and Roadmap

The engine is developed experimentally: implement one coherent idea, prove correctness, measure fixed-work behaviour, run a strength test when appropriate, then keep or revert it.

## Established results

The following results are recorded in the repository’s experiment reports:

| Change | Result | Decision |
|---|---:|---|
| Slow Stockfish 18 calibration | 4,200 games at `30+0.3`; approximately 2503 local crossing | Bracketed by 50.4% at 2500 and 43.3% at 2550; timeout-excluded sensitivity is 2500 |
| Stockfish 18 limited-strength calibration | 1,200 games; approximately 2321.5 local crossing | Fast-control baseline retained; do not combine it with the slower campaign |
| v1 versus `v0.4.0` | 299 wins, 18 losses, 83 draws | Released; +303 +/- 37 Elo in this test pool |
| Mobility evaluation | 11.8% fewer nodes | Kept |
| Stack-based move lists | 11.5% faster | Kept |
| Clock and material fast path | 4.4% faster | Kept |
| Null-move pruning | 3.1% fewer nodes | Kept |
| Quiescence SEE pruning | 38-28-34 match | Kept |
| Continuation history | 37-31-32 match | Kept |
| Root threads | 1.51-1.68x measured throughput | Kept; Elo not yet proven |
| Original root-parallel version | 0/100 in safety match | Reworked before acceptance |
| Correction history | 34-34-32 match | Reverted as neutral |
| Selection-based move ordering | 17.5% slower | Reverted |
| Small NNUE candidate | 2-37-1, 158,699 positions, 71.8% input coverage | Rejected |
| Five-million-position NNUE | 32.5% over 400 games versus classical | Rejected; pipeline retained |

These figures are not mixed into one synthetic score. Node reductions, throughput gains, and match outcomes answer different questions.

## Baseline teacher budget

The teacher budget is now resolved: 127,784 same-position 5k-vs-20k searches
had 97.499% score-sign agreement, leaving 3,196 disagreements. The project
selected 20k for the first 5M baseline despite its fourfold node cost because
the measured host projects to about 21 hours and the changed signs are material.

## Current work

The [active roadmap](https://github.com/tiraaamisuuu/Forklift/blob/main/docs/ULTIMATE_ROADMAP.md#current-handoff)
owns the experiment queue and decision criteria. The [v1 record](https://github.com/tiraaamisuuu/Forklift/blob/main/docs/V1_ROADMAP.md)
preserves the original milestones. For a longer view see the
[research horizons](Ultimate-Roadmap.md).
