# Research and engineering contribution ledger

This ledger separates newly implemented project designs from established
techniques and measured outcomes. Names are not novelty evidence. Neither
Stockfish parity nor a state-of-the-art result is claimed.

## New project designs and prototypes

| Contribution | What exists | Evidence and limits |
| --- | --- | --- |
| [Proof-Budgeted Singular Search (PBSS)](designs/2026-10-13-proof-budgeted-singular-search.md) | A new Forklift admission scheduler allocating ordinary search work to singular verification; exact work ledger, UCI option and bounded arithmetic. | Implemented and correctness-tested. First grid includes fewer-node and worse-cost outcomes, changed moves and a nonbinding setting. No strength gain or literature novelty established. |
| [RIFT-v1](designs/2026-10-13-rift.md) | Rarity, instability and disagreement guide the planned allocation. The collector preserves recorded move history and isolates holdout inputs. The executor supports zero-screen-cost controls. | [Real Stockfish pilot](experiments/2027-01-01-rift-replay.json) with random allocation, 16 queries, 6 usable CP scores and 10 excluded bounds. No empirical result yet for the signal-based policy. |
| [Joint NNUE and AVX2 evaluation](../docs/results/2027-01-01-forklift-strength.md) | Trained direct and R8 variants with two seeds. Packed output weights and fused the direct and eight residual dot products for supported networks. | [Paired costs](experiments/2027-01-01-fused-cost.json) separate identical-search overhead from the effect of changing the evaluated moves. Single-machine engineering measurements. |

PBSS was designed during the October 13 work. RIFT's working hypothesis
already existed in `RESEARCH_QUESTIONS.md`; its selector/audits are the new
implementation. A paper must review prior art beyond the scoped scans and
compare appropriate baselines across independent data/training seeds.

## Established techniques: implementation and measurement status

- [Optional residual-head NNUE](../docs/results/2026-10-15-nnue-residual-head.md):
  independently implemented small nonlinear head, V2 fixed-point format,
  Python/C++ inference paths, strict warm starts and frozen-transformer controls.
  CPU correctness/export checks now pass. The initial scalar R4/R8 cost pilot
  took 2.09x/3.17x direct time. Subsequent
  [clip-once/certified SIMD](../docs/results/2026-10-15-nnue-residual-simd.md)
  reduced old residual elapsed time by 49.56%/64.35% on identical trees;
  costs are now about 1.09x/1.21x direct in a small shared-host sample.
  An eight-update CPU training pilot found negligible quality differences
  versus an equally trained direct control. No production candidate,
  model-quality/strength gain or scholarly novelty claim; retain promotion gates.
  A subsequent [two-seed GPU head study](../docs/results/2026-10-15-nnue-head-study.md)
  completed matched 20-epoch arms on an audited 250k/32k/32k activation cache.
  Its sub-1% validation gains and inconclusive game-cluster test intervals failed
  the predeclared screen, so no matches or promotion followed. This is useful
  negative research evidence and reusable tooling, not a claimed strength gain.
  The other entries below have their own, separate measured evidence.

- [Certified NNUE output kernel](../docs/results/2026-10-13-nnue-certified-output.md):
  load-time absolute-bound proof, exact SSE2/32-bit output, portable 64-bit
  fallback. Ten identical-tree pairs showed median paired throughput +23.25%
  on four positions under concurrent confirmation load. This is a systems
  implementation/measurement contribution, not a new chess algorithm.
- [Fused accumulator deltas](../docs/results/2026-10-13-nnue-fused-updates.md):
  an earlier independent ten-pair sample showed about +20.5% paired throughput.
  Do not multiply separately measured gains into a claimed combined result
  without a direct comparison under one protocol.
- [Singular extensions](../docs/results/2026-10-13-singular-extensions.md):
  established selective deepening, implemented opt-in with excluded-root TT
  isolation, legal TT identity, path limits and NNUE parity. No equal-time
  strength promotion yet.

## Engineering evidence and reporting

Forklift combines experimental search budgeting, leakage-aware NNUE sampling
and exact vectorized inference. The [certified output study](../docs/results/2026-10-13-nnue-certified-output.md)
measured a 23.25% median paired throughput gain on a Ryzen 9 5900X. Ten
pairs used four positions and preserved the search tree. The host was shared.
This measurement concerns inference cost during search. Playing strength
requires separate equal-time games.

PBSS and RIFT remain research prototypes. The toy payoff is a simulation.
Neither establishes a training gain, literature novelty or Stockfish parity.
For this collaborative work, credit each contributor's actual role and
follow the venue's authorship, tool-use and disclosure requirements.

## Research backlog

The [active roadmap](../docs/ULTIMATE_ROADMAP.md#next-steps-in-order)
sets the order of work. These questions remain open.

1. Collect audited cheap signals from a real training-only pool and execute
   random/rarity/RIFT label plans under recorded **actual** teacher compute.
2. Evaluate PBSS on tactical/endgame holdouts, then compare useful candidates
   at equal time. Do not tune on the permanent test set or partial scores.
3. Replicate certified inference timing on idle and other hardware; use
   equal-time matches only to assess strength, not to validate bit-exact speed.
