# Forklift: Ultimate Roadmap

The goal is to make Forklift stronger at a stated time and compute budget,
without giving up correctness, interactive use or reproducibility. Beating
the Magnus bot and challenging unrestricted Stockfish are long-term targets.
Neither has been established. The numbered horizons are a backlog. The queue
below sets the order for current work.

## Current handoff

**2 January 2027 · base `d785abf` · worker screen interrupted.** Begin with
[setup and tests](DEVELOPMENT.md#development-environment-verification).
The [file map](codebase/STRUCTURE.md) covers the code and research archive.
For every subsequent handoff update this section, link the new evidence and
leave historical results dated.

| Question | Evidence and decision |
|---|---|
| What is protected? | [Frozen champion](../research/champion.json) `071b4b624629ead2326b8ff03cace89b0520aa1f`, one classical thread, 256 MiB. Current development code has moved on. The [staged picker](results/2026-09-11-clock-management.md) passed the strength boundary but a time forfeit blocked promotion. The registered champion still governs acceptance. |
| Which evaluation should I use? | Ordinary UCI starts classical. [Verified shared V1](NNUE.md#verified-shared-model-in-the-web-ui) passed its separate 800/1,200-game confirmation and 61 checks. It remains an explicit profile. Direct and R8 from joint training are candidates. |
| What improved? | [Joint training and inference](results/2027-01-01-forklift-strength.md) measured 27.64% lower median NNUE elapsed time for `0acf55c` vs `21f9ffb` on the four-position test. The material projection missed its gate. R8 scored 56.25% in 80 games against direct, with a 46.875–65.0% paired interval. Even play remains plausible. |
| How strong is it? | [R8 at 10+0.1](results/2027-01-01-r8-rating.md) scored 64 wins, 16 draws and 64 losses against limited Stockfish 18. Local crossing 2603, paired 95% interval 2510.5–2660, alternative fit 2550. Earlier builds scored about 2321.5 at 10+0.1 and 2503 at 30+0.3. Different contracts preclude a measured gain by subtraction. A separate direct-model build lost all 12 unrestricted games. |
| Why parallel search? | [Source audit and timings](results/2027-01-01-stockfish-18-audit.md) found the root split spent 78.4% of time on the first move alone across 12 searches. Six threads yielded 1.36× R8 throughput and 1.71 busy processors. Stockfish AVX2 yielded 5.11× and 5.97 respectively. Engine node definitions differ. These are control measurements. |
| What shipped in development? | `8324011` added the opt-in UCI `Independent Workers` mode. Helpers have private boards, histories and depth schedules, sharing a TT. The lead worker controls the answer and clock. Budgets under 100 ms use a single worker. `3bab07f` added invariants. The pre-screen Release suite passed 16/16 and the core suite passed ten repeats. `d785abf` added the [runner](../scripts/worker_screen.py). |
| What remains unknown? | The [frozen plan](../research/experiments/2027-01-01-workers-plan.json) predates implementation. [Attempt one](../research/experiments/2027-01-01-workers-interruption.json) last logged 192 of 512 searches. The runner writes only at completion. No archived result, speedup, rating gain or pilot match exists for this mode. |

### Next steps in order

1. **Cloud or local, inexpensive.** Repeat the [focused checks](codebase/TESTING.md)
   on the intended SHA. The [offline tests](../tests/worker_screen_tests.py)
   now cover missing, reordered or duplicated rows, one-thread mismatches,
   incomplete depth pairs and cross-platform replay. The [live lifecycle test](../tests/worker_uci_stress.py)
   passed on the portable Windows build with and without R8. Repeat on
   the native test binary. Check its digest before and after timing. Keep
   any interruption journal outside the measured interval. Never pool the
   interrupted attempt with a restart.
2. **Local Windows CPU, next measurement.** Follow the
   [worker protocol](BENCHMARKING.md#independent-worker-study) on an idle
   host. Use one executable for both modes, the same R8 weights and 128 MiB
   per engine. Restart at row one in a new directory. Record all 32 positions
   at 1/2/4/6 threads, fixed depth 10 and 350 ms. Replay the output. Report
   depth failures, deadline excess, CPU use and reference disagreements.
3. **Decide before playing.** Require six-thread median paired wall-time
   speedup above 1, at least four CPU seconds per second and no safety or
   one-thread regression. If any check fails, preserve that outcome and
   investigate helper overlap, cache contention and stop latency. If all
   pass, run only the planned 40-game pilot. Report colour-pair uncertainty
   and every failure. The bundle changes both scheduling and aspiration
   behaviour. Isolate these in a follow-up before attributing causality.
   Any promotion needs separate, adequately powered equal-clock evidence.
4. **Independent correctness work.** Add a bare-king stalemate regression
   for the [forced Qc7 example](results/2027-01-01-stockfish-18-audit.md#3-a-shared-blind-spot-at-the-search-horizon).
   Include mate and escape controls, mirrored positions and narrow windows.
   Keep a fix out of the worker comparison. Next profile redundant evaluation,
   deferred move generation and incorrect late reductions separately.
5. **Later research.** Confirm retained continuation history and quiescence
   pruning at a slower clock. Compare R8 with verified V1 on fresh openings.
   The [RIFT pilot](../research/experiments/2027-01-01-rift-replay.json)
   produced six usable scores from 16 random requests. Measure exact-label
   yield at equal teacher cost before comparing selection strategies. Reserve
   the RTX 4070 Ti for controlled threat-feature experiments with matched
   training budgets, game-disjoint holdouts and quantized CPU checks.

The [research ledger](../research/CONTRIBUTIONS.md) separates project designs
from established methods. A possible paper could ask whether first-move
time measured at completed depths predicts which scheduler reaches better
decisions at equal time. Compare fixed policies first, hold out test games
and check prior work before making a novelty claim.

## Permanent rules

Every strength change follows the same loop:

```text
idea -> invariant tests -> fixed-work benchmark -> short paired test
     -> statistically powered confirmation -> promote or reject -> archive
```

- Compare candidates with the current champion using identical openings,
  colors, hardware, threads, hash and time controls.
- Separate speed, node-count and playing-strength claims. None substitutes for
  the others.
- Preserve binaries, commits, manifests, PGNs, logs, checksums and decisions.
- Use SPRT or confidence intervals rather than stopping when a result looks
  attractive.
- Keep correctness ahead of Elo. A fast engine that occasionally plays an
  illegal move is a broken engine.
- Keep the best proven configuration as the default; experimental systems stay
  opt-in until they earn promotion.
- Report absolute Elo only against a documented, calibrated opponent pool.

## Horizon 0: establish the truth

Before optimizing against a guessed rating, establish a durable baseline.

- Completed Stockfish ladders at two time controls. Preserve their separate contracts.
- Add a second independent engine pool to reduce opponent-specific bias.
- Publish hardware, operating system, compiler, opening suite, adjudication,
  concurrency, hash, threads and confidence intervals with every rating.
- Calibrate the desktop presets separately because Eco and Performance+ spend
  very different resources.
- Add tactical, quiet-position, endgame and time-management suites alongside
  match play.
- Build a regression dashboard covering correctness, nodes, NPS, time losses,
  crashes and relative Elo.
- Feed compact result summaries into the versioned research notebook while
  keeping large raw evidence in `E:\Dev\Forklift-Research`.
- Preserve the measured 2321.5 `10+0.1` crossing and bracketed 2503
  `30+0.3` crossing as separate local-pool anchors; never collapse them into a
  universal rating claim.

**Exit gate: achieved.** The project now has rerunnable rating evidence at two
time controls and a frozen post-v1 champion binary. Future rating work should
add independent opponents and desktop-preset calibration rather than repeat
the same Stockfish ladder without a specific hypothesis.

## Horizon 1: maximize the single-thread classical engine

The fastest path to a stronger hybrid engine is a stronger search and a strong
independent evaluator.

### Search

- Measure how often the existing staged picker scores quiet moves that never
  get searched. Compare verified hash-move-first generation with the current
  eager list while preserving legality and move order.
- Confirm and tune continuation history and quiescence SEE pruning.
- Singular extensions now have a bounded, opt-in implementation (2026-10-13),
  with excluded-root TT isolation and cross-platform correctness checks.
  Equal-time strength evidence remains outstanding; see the
  [implementation report](results/2026-10-13-singular-extensions.md).
- Keep [ProbCut](results/2026-09-27-probcut-diagnostic.md) opt-in. Its
  100-game screen scored 48.5%. Extend cutoff invariants before testing
  more aggressive pruning.
- Explore context-aware LMR, history pruning, capture history, correction
  histories, improving flags and better extension/reduction interactions.
- Refine aspiration windows, mate-distance pruning, null-move verification,
  quiescence checks and transposition-table replacement.
- Improve principal-variation stability and make stop handling effectively
  instantaneous without corrupting completed iterations.
- Mine tactical failures and search explosions into permanent regression tests.

### Classical evaluation and time management

- Tune piece values, piece-square terms, mobility, king safety, pawn structure,
  passed pawns, space, threats and endgame scaling as a joint parameter system.
- Use automated tuning rather than accumulating hand-adjusted constants.
- Add phase- and volatility-aware time allocation, panic time, ponder support
  and robust behaviour under increments, delays and low-clock conditions.
- Calibrate every desktop automatic-time profile against both strength and
  latency goals.

**Exit gate:** each retained feature passes correctness checks and a properly
powered match; the combined candidate then beats the frozen v1 champion.

## Horizon 2: make the hot path hardware-efficient

- Profile before changing representations; optimize measured bottlenecks only.
- Evaluate bitboards and magic, PEXT or hybrid attack generation against the
  current representation.
- Make board state, move lists, histories and transposition entries cache-aware.
- Reduce unpredictable branches, allocations, copies and false sharing.
- Add SIMD kernels for NNUE and suitable board operations, with scalar fallbacks.
- Produce tuned x86-64, AVX2, AVX-512, ARM64 and Apple Silicon builds where the
  gain justifies separate artifacts.
- Measure link-time optimization, profile-guided optimization and compiler
  variants on real searches rather than microbenchmarks alone.
- Track nodes per joule and thermal throttling as well as nodes per second.

**Exit gate:** reproducible speed gains with an identical search tree, followed
by equal-time matches proving that the speed translates into strength.

## Horizon 3: production NNUE

The five-million-position HalfKP-v1 experiment proved the pipeline, not the
network. The next effort changes the information available to the model and the
quality of its data before simply multiplying training time.

- Oversample the measured unseen and low-frequency HalfKP features.
- Build stricter filters for duplicate, trivial, corrupted and highly biased
  positions while preserving game-disjoint validation.
- Compare teacher score, WDL/result and blended objectives with controlled
  ablations.
- Prototype two-perspective accumulators, king/input buckets, HalfKAv2-like
  features, threats and multiple material/PSQT subnetworks.
- Tune network width and depth against inference cost, cache pressure and Elo.
- Add quantization-aware training and optimized incremental accumulator refresh.
- Expand validation slices for tactical positions, endgames, king exposure,
  unusual material and rare features.
- Run automatic checkpoint gauntlets so weak networks stop consuming match
  resources early.
- Promote a network only after it beats the classical champion on more than one
  time control and remains stable across supported CPUs.

**Exit gate:** the first NNUE-enabled champion with a statistically supported
gain over the best classical build.

## Horizon 4: scalable parallel search

- Fully profile duplicate work, shared-TT contention and worker utilization in
  the existing root-parallel search.
- Run equal-resource 1/2/4/6/8/12+ thread scaling matches, not throughput-only
  benchmarks.
- Compare the implemented independent-worker mode against root splitting.
  Test different depth schedules and information sharing separately.
- Partition or align hot shared structures to reduce contention and false
  sharing.
- Add NUMA-aware thread and memory placement on multi-socket hosts.
- Preserve the existing UCI Hash and Threads settings. Profile before adding
  affinity controls.
- Explore multi-process and multi-node analysis only after one-machine scaling
  is sound.

**Exit gate:** more threads produce repeatable equal-wall-time Elo gains without
breaking determinism-sensitive tests or interactive stop behaviour.

## Horizon 5: build the data flywheel

- Generate large, diverse self-play corpora using paired openings and controlled
  randomization.
- Mix strong external-teacher labels, Forklift search labels and game outcomes
  only through measured ablations.
- Mine rare structures, tactical disagreements, horizon effects, endgames and
  positions where champion and candidate strongly disagree.
- Deduplicate across generations and maintain permanent holdout sets.
- Track dataset lineage from source game through sample, label, training run,
  quantized network and match decision.
- Continuously compare fresh-only, replay-buffer and curriculum strategies.
- Re-label strategically when a new champion makes the old teacher stale.

**Exit gate:** a reproducible cycle in which new data can create a candidate,
test it and either promote or reject it without manual bookkeeping.

## Horizon 6: distributed experimentation

Build a Fishtest-style service for Forklift:

- A coordinator queues tests, verifies builds and assigns paired games to
  trusted workers.
- Workers report PGNs, crashes, timing data, hashes and reproducibility metadata.
- SPRT stops decisive tests early; fixed-game confidence intervals remain
  available for release gates.
- SPSA or another suitable optimizer tunes coupled parameters against match
  outcomes.
- Resource quotas prevent speculative tests from starving confirmations.
- A public experiment ledger shows the hypothesis, patch, result and decision,
  including failures.
- Reproducible containers and signed/checksummed artifacts make remote results
  auditable.

**Exit gate:** contributors can donate CPU time and the platform can safely turn
it into trustworthy engineering evidence.

## Horizon 7: complete the practical engine

- Add Syzygy probing and exact tablebase-aware search and adjudication.
- Complete pondering, MultiPV, searchmoves, analysis mode and robust UCI option
  handling.
- Support Chess960 without weakening standard-chess correctness.
- Investigate opening-book learning while keeping book and engine strength
  separately measurable.
- Add import/export, analysis annotations, clocks, game history and accessible
  keyboard operation to the desktop client.
- Ship signed, reproducible installers and automatic update checks with a clear
  offline path.
- Maintain fuzzing, sanitizers, perft, protocol torture tests and long-running
  stability matches on every supported platform.

**Exit gate:** Forklift is dependable as a tournament engine, analysis engine,
desktop opponent and research platform.

## Horizon 8: a separate neural-search research line

AlphaZero- and Leela-style work should begin as a sibling experiment, not a
rewrite of the proven alpha-beta champion.

- Implement a policy-and-value network plus batched GPU inference.
- Add Monte Carlo Tree Search with correct virtual loss, batching and tree reuse.
- Generate self-play games, train from policy/value targets and repeatedly pit
  new networks against the current neural champion.
- Scale self-play workers and training independently behind versioned formats.
- Compare pure MCTS, alpha-beta and hybrid systems at equal hardware and time.
- Experiment with a policy network for alpha-beta move ordering and a value
  network for selective evaluation before considering full replacement.
- Research distillation between the alpha-beta and neural-search branches.

**Exit gate:** the neural branch wins a fair match or contributes a measured
component gain. Otherwise it remains valuable research without displacing the
main engine.

## Horizon 9: frontier-scale hardware and research

- Distribute self-play and testing across university, community and rented
  compute with strict cost and provenance tracking.
- Support efficient GPU training and inference backends without coupling the
  core engine to one vendor.
- Study larger networks, mixture-of-experts ideas, uncertainty-aware evaluation,
  learned time allocation and opponent-independent opening discovery.
- Explore distributed analysis, persistent analysis caches and collaborative
  opening-tree research.
- Optimize for laptops, desktops, servers and low-power ARM devices as distinct
  resource classes.
- Publish datasets, networks, tooling and negative results where licensing and
  storage permit.

**Exit gate:** each expensive programme demonstrates that its extra compute
buys useful strength, knowledge or accessibility.

## Horizon 10: assurance and longevity

- Add property-based and coverage-guided fuzz testing for move generation,
  FEN/UCI parsing, make/unmake and serialization.
- Differential-test rules and perft against independent trusted engines.
- Formally specify the most failure-prone state transitions where practical.
- Harden network, archive and model loaders against malformed inputs.
- Keep file formats versioned and migration-tested so old experiments remain
  usable.
- Automate reproducible releases, dependency review, provenance and long-term
  artifact checks.
- Document architecture well enough that a future maintainer can reproduce the
  current champion from source and evidence alone.

## The infinite loop

There is intentionally no final box named “done.” After the last listed horizon,
Forklift returns to measurement: find the largest remaining weakness, design the
smallest experiment that can test it, and promote only what survives. New
algorithms, hardware and research can be inserted into the same loop without
lowering its evidence standard.

See the [current handoff](#current-handoff) for immediate work and
[the promotion procedure](BENCHMARKING.md#serious-acceptance-testing) for
the frozen champion. Distributed trials and policy/value research remain
later horizons.

## External design references

- [Stockfish Fishtest](https://github.com/official-stockfish/fishtest) for
  distributed paired testing and statistical experiment management
- [Stockfish NNUE technical documentation](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)
  and [trainer](https://github.com/official-stockfish/nnue-pytorch) for sparse
  incremental networks, feature sets, quantization and checkpoint matches
- [Leela Chess Zero architecture](https://lczero.org/dev/lc0/architecture/),
  [project overview](https://lczero.org/dev/overview/) and
  [training runs](https://lczero.org/play/networks/) for a separated
  self-play/policy/value research system
- [AlphaZero paper](https://arxiv.org/abs/1712.01815) for the original general
  self-play reinforcement-learning programme across chess, shogi and Go
