# Why Stockfish 18 is strong and where Forklift R8 loses time

**Start with the parallel search.** On the four positions tested, Forklift
spent **78.4% of its six-thread search time looking at the first move alone**.
The other workers could only help after that move returned. This explains a
large part of the observed throughput gap on this machine. It cannot explain
the gap in one-thread playing strength. There, investigate evaluation reuse,
move ordering, search selectivity and neural features separately.

## Scope and evidence

The reference is [Stockfish 18](https://github.com/official-stockfish/Stockfish/tree/cb3d4ee9b47d0c5aae855b12379378ea1439675c),
tag `sf_18`, the release used for the benchmarks. The
[inventory](../../research/experiments/2027-01-01-sf18-inventory.json) covers all
100 tracked files from the release tree, including 65 under `src/` and 18 under
`src/nnue/`. It records Git blob IDs, line counts, quoted includes and workflow
jobs. The review traces execution paths through the engine and maps the
supporting code by subsystem. The file scan is exhaustive. Manual inspection
focused on the decision paths below. This is an architectural review with
local experiments. It does not certify every line, audit the separate training
and Fishtest repositories, or attribute a specific Elo gain to any component.

Forklift's comparison build was `7f383f0` with the H256 R8 network from seed
202610161. The [ladder and speed study](2027-01-01-r8-rating.md) separates
weakened opponents from the full-strength AVX2 timing runs. The
[earlier study](2027-01-01-forklift-strength.md) covers model training and the
unrestricted match. The only engine source change for this review is optional
instrumentation built into a separate test executable. No playing defaults
changed. The proposals below describe independent experiments for Forklift.

## 1. Why five extra workers buy so little

| Measurement | Forklift R8 | Stockfish 18 AVX2 |
|---|---:|---:|
| One thread, median engine-reported nodes/s | 1,057,993 | 1,022,731 |
| Six threads, median engine-reported nodes/s | 1,434,169 | 5,228,683 |
| Within-engine throughput multiplier | 1.36× | 5.11× |
| One thread, process CPU seconds per wall second | 0.99 | 1.00 |
| Six threads, process CPU seconds per wall second | 1.71 | 5.97 |

The speed rows use three one-second trials per position. The independent
[process-time check](../../research/experiments/2027-01-01-r8-search-audit.json)
used `GetProcessTimes` around UCI play on Windows. It sums user and kernel CPU
time over the four two-second searches and divides by total elapsed time.
It ran once per position and setting, after a warmup and hash clearing.
That gives an average number of logical processors busy for the process.
It includes all its threads and can include overhead. The sample is too
small for a general hardware claim. Node definitions differ between engines.

[Stockfish's worker loop](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/thread.cpp#L118-L199)
keeps threads alive between searches. The [search entry](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L183-L239)
starts full iterative deepening in the helpers and the main worker. Each
maintains its own position, search stack and root ordering. Information
crosses between workers through the shared transposition table (TT) and
some shared histories. They can work on different depths. The main worker
manages the clock and requests a coordinated stop. In ordinary timed,
single-PV, unrestricted play, [final selection](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/thread.cpp#L347-L410)
can use votes weighted by depth and score, with special treatment for
decisive scores. Fixed-depth, mate, skill-limited and MultiPV searches have
different selection rules. The price is duplicated search and variable runs.

Forklift [creates a worker pool per search](../../src/search.hpp#L1286-L1309)
and reuses it across depths. At each depth [one caller searches the first
root move](../../src/search.hpp#L1363-L1426) with a full window. This establishes
a score to beat. Only then can the pool take remaining moves from a queue.
Each worker searches first with a narrow window and repeats with a full
window on an improvement. Everyone waits for the last job before advancing
to the next depth. If the first move consumes the remaining time, the other
workers do no work at that depth. The single-thread path uses aspiration
windows. The parallel path differs in both scheduling and window policy.
Budgets under 100 ms [fall back to single-thread search](../../src/search.hpp#L1510-L1521).

### Direct measurement of that wait

The [optional timer](../../tests/root_timing.cpp) records disjoint intervals
around the first root call and the remaining queue, including partial final
iterations. Each position got three visits with fresh search state, six
workers, 256 MiB hash and a two-second budget. The table uses sums across
visits, including the unfinished work. Position numbers follow the
[raw measurements](../../research/experiments/2027-01-01-r8-root-timing.json).

| Position | First move share of time | First move share of nodes |
|---|---:|---:|
| 0 · initial position | 63.6% | 44.4% |
| 1 · middlegame with Bg5 | 64.2% | 37.2% |
| 2 · middlegame with Bg2 | 92.7% | 80.3% |
| 3 · rook ending | 93.2% | 90.6% |
| All 12 searches | **78.4%** | **59.1%** |

Only 21.5% of elapsed time fell in the queue phase. Even if all six workers
were busy throughout that phase, the two phases at these observed durations
would account for roughly `0.784 × 1 + 0.215 × 6 = 2.07` busy processors.
That is consistent with the separate 1.71 measurement. This bound applies only to
the observed schedule. A redesigned engine could spend time differently. Large
variation between positions and iterations warrants a larger suite.

To repeat with the [native build](2027-01-01-forklift-strength.md) and local R8 weights,
run these commands from the checkout root. Each JSON line corresponds to one
FEN in input order. The normal UCI target omits the timing code.

```powershell
cmake --build build-study --config Release --target root-timing
$data=Get-Content -Raw research/experiments/2027-01-01-r8-uci-throughput.json | ConvertFrom-Json
$fens=$data.avx2.fens
$inputs=$fens+$fens[3,2,1,0]+$fens[1,2,3,0]
$inputs | & build-study/Release/root-timing.exe networks/joint-r8-202610161/joint-r8.nnue
```

### First engine experiment

Keep the current root split as control. Add an opt-in mode where the
single-thread search owns the answer and five helpers start immediately
with local state, the common TT, a shared stop flag and one deadline.
Let only the main worker advance TT age, control the clock and publish the
last completed principal variation (PV). Respect `searchmoves` and repetition
history in every worker. Start with the same window policy as single-thread
search. Record per-worker nodes, completed depth, TT hits and duplicate
work on a sampled set of keys. Test voting separately so that a result
can be attributed to scheduling or selection.

Proposed screen before matches:

1. Reproduce single-thread fixed-depth scores and node counts. Test stop,
   immediate restart, forced moves, short clocks, mate scores, hash resize,
   network reload and shutdown under load. Check thread safety.
2. Use at least 32 fixed positions stratified by phase, with shuffled
   paired trials at 1, 2, 4 and 6 threads. Record process CPU time, elapsed
   time to a reference solution, legal PV, deadline overshoot and errors
   against a held-out analysis. Keep total hash and model fixed.
3. Investigate a candidate that sustains at least four CPU seconds per
   second at six threads and improves median time to a correct solution.
   Reject regressions in timeouts or one-thread behaviour. Extra activity
   alone can be duplicated work. Require a fresh paired, equal-clock match
   against current R8 before changing the default.

## 2. What matters even on one thread

A deeper reported search does not imply that every branch received that
many moves of analysis. The engine needs a reliable score for quiet positions,
an accurate guess at the best move, and good decisions about when it can
safely stop investigating alternatives. These parts affect one another.

### Save evaluations separately from search results

[Stockfish's TT](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/tt.cpp#L35-L151)
packs three 10-byte entries into a 32-byte cluster. It retains a short key,
move, depth, search value and bound, raw static evaluation, age and PV
information. A lower bound from search and a neural estimate have different
meanings. [Main search](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L701-L748)
can reuse the latter before applying current corrections.
[Quiescence](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L1542-L1616)
also probes the table and stores results. The search handles score conversion
for mate distance and the fifty-move clock.

Forklift's [four-slot clusters](../../src/chess_types.hpp#L220-L345) use two
atomic words per slot with a key XOR and a packed result. They omit a
separate static evaluation. [Main search](../../src/search.hpp#L691-L757)
usually evaluates before probing. Its depth-zero entry can hit the TT, but
recursive quiescence has no dedicated TT probe. Before expanding every slot,
count evaluation calls already covered by a usable entry. Try a small private
cache of uncorrected static scores at fixed total memory. Key all inputs that
affect the score and invalidate on model or blend changes. Keep draw and
repetition handling ahead of reuse. Require identical fixed-depth results
and fewer evaluations. Test quiescence bounds as a separate tree change,
including negative depth semantics, mate scores, excluded moves and rule-50
cases. Keep Forklift's concurrency safety checks.

### Order the promising moves before paying for the others

[Stockfish's move picker](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/movepick.cpp#L215-L305)
tries a suitable hash move first, separates captures using a threshold
static exchange evaluation (SEE), and postpones quiet generation and
sorting until needed. It can skip quiet moves and has paths for evasions
and ProbCut. [Position](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/position.cpp#L497-L573)
combines square lookup, occupancy bitboards, king blockers and checks,
with special legality handling. The [SEE test](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/position.cpp#L1295-L1392)
can answer a threshold question without resolving every exchange.

Forklift already [fast-accepts many legal moves](../../src/board.hpp#L751-L815)
and generates tactical moves separately in quiescence. Main search
[builds a full legal list](../../src/search.hpp#L851) before its
[staged picker](../../src/search.hpp#L350-L407) classifies all moves and
scans for the next one. Even an immediate cutoff on the hash move incurs
much of this cost. [SEE](../../src/see.hpp) walks a square array to find
attackers. First count full lists, quiet scores and SEE calls wasted on
first-move cutoffs. Then try a verified hash move before full generation.
The packed TT move only gives origin, destination and promotion. Reconstruct
capture, castling and en passant flags, reject illegal moves and avoid
searching the move twice. Check identical move ordering on the fallback
path, perft, pins, checks, promotions and en passant. The previous
[selection-scan experiment](../../README.md#performance) is a reason to
measure avoided work before changing sort policy.

### Spend depth where the risk of a mistake is high

[Stockfish search](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L870-L1296)
combines razoring, reverse futility, verified null moves, internal reductions,
ProbCut, move pruning, singular extensions and late move reductions (LMR).
The decision to search a late move less deeply depends on context, including
the node type, ordering, history, expected cutoffs and prior scores. A
promising reduced result can trigger more work. [History tables](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/history.h#L131-L185)
record which moves work after other moves and in particular pawn structures.
[Correction history](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L80-L119)
also learns evaluation errors associated with pawn, minor-piece, non-pawn
and continuation patterns. History can affect both ranking and pruning.

Forklift already uses iterative deepening, principal variation search,
verified null moves, razoring, history-sensitive LMR and continuation
history. It also has [optional ProbCut](2026-09-27-probcut-diagnostic.md)
and [singular search](2026-10-13-singular-extensions.md). A prior
pawn-correction test did poorly. A useful next question is which moves the
current reductions dismiss incorrectly. Sample a fixed fraction of reduced
fail-lows, repeat them at full depth with isolated search state and log
whether they raise alpha. Stratify by phase, check threats, move index,
history and margin. Test one predictor against held-out games before using
it to adjust reductions. Charge the extra sampling work to the experiment.
Blindly enabling every option would make any change hard to explain.

### Improve the information reaching the neural evaluator

[Stockfish's architecture](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/nnue/nnue_architecture.h#L39-L73)
has a 1024-wide and a 128-wide transformer. Both use king-relative,
horizontally mirrored piece features. The [large network adds threat
features](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/nnue/nnue_feature_transformer.h#L80-L101)
that encode selected attacker and target relations. A pairwise product
of clipped activations, sparse first affine layer, nonlinear layers and
[one of eight piece-count stacks](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/nnue/network.cpp#L179-L196)
provide additional capacity. A piece-square component contributes alongside
the positional output. [Evaluation](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/evaluate.cpp#L49-L90)
uses the small network in materially imbalanced positions and rechecks
uncertain results with the large one. It also accounts for material,
complexity, optimism and the fifty-move clock.

The [accumulator stack](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/nnue/nnue_accumulator.cpp#L142-L274)
uses pending differences, forward and backward updates and refresh caches.
The point is to avoid rebuilding a large input for every leaf. Forklift R8
uses [256 HalfKP units per perspective](../../src/nnue.hpp#L282-L341) and
eight residual hidden units. Those eight units are part of one correction
network. Forklift [updates immediately after moves](../../src/search.hpp#L215-L223)
and refreshes the affected perspective on a king move. It has no explicit
attack relation input. The [earlier material projection](2027-01-01-forklift-strength.md#what-training-achieved)
lost to the direct model on the diagnostic set, so adding material groups
alone has weak support here.

Use the RTX 4070 Ti for a matched training study. Compare R8 with a
parameter-matched control and an R8 variant with a small attack/defence
input. Hold games, teacher budget, update count, seeds and outcome targets
fixed. Split by whole game, check for duplicate effective positions and
reserve untouched games for final testing. Report overall and tactical
Brier score, paired uncertainty, quantized C++ agreement and CPU time per
search. Compare exact full refresh against incremental updates after
captures, promotions, king moves, castling and en passant. Advance only
models whose prediction benefit survives inference cost in timed play.
This tests a feature hypothesis using existing methods. No novelty or Elo
gain is claimed.

## 3. A shared blind spot at the search horizon

Use `k7/3Q4/2K5/8/8/8/8/8 w - - 0 1`. Force `d7c7` with UCI
`searchmoves`. After 1.Qc7 Black has no legal move and is outside check.
This is stalemate. The test constrains the move to isolate its score. It
does not show that either engine would choose the move freely.

| Forced move | Ground truth | R8 at depth 1 | Stockfish 18 at depth 1 | Both at depths 2 and 3 |
|---|---|---:|---:|---|
| Qc7 | Draw | +701 cp | +484 cp | 0 cp |
| Qb7 | Mate | Mate in 1 | Mate in 1 | Mate in 1 |
| Qd6 | Game continues | +879 cp | +480 cp | Positive evaluation |

The [script](../../scripts/audit_search.py) verifies the children with
python-chess and repeats them with a file reflection, colour reversal and
both together. Both engines missed all four depth-one stalemates and
correctly identified all four mates. [Raw scores](../../research/experiments/2027-01-01-r8-search-audit.json)
use the root player's perspective. No tablebases were configured.

Forklift's [quiescence search](../../src/search.hpp#L543-L655) checks
evasions when in check. Outside check, it can return a static score without
finding out whether a legal quiet move exists. Static pruning can return
even earlier in main search. [Stockfish checks a narrow stalemate case](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L1697-L1726)
after certain captures. The quiet queen move misses that condition. A
small correctness patch could check for any legal king escape first when
the defender has only a king, before early static returns. Test the same
positions at narrow windows, plus escapes, captures, pinned defenders,
pawn blockades and repetition. A king-only check covers a subset of
stalemates. Measure its cost before considering a broader legality test.

## 4. The rest of the system

- [Clock management](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L477-L538)
  adapts to falling scores, move stability, best-move effort and worker
  disagreement. [Forklift's budget](../../src/time_management.hpp) already
  considers complexity, remaining time, increment and overhead. Track
  losses from changing the best move late against deadline overruns under
  each scheduler. Recheck very short clocks before changing reserves.
- [Tablebase probes](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp#L802-L869)
  and [root handling](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/syzygy/tbprobe.cpp)
  can provide endgame outcomes when the files are available. File-backed
  Syzygy knowledge cannot explain the runs here. An endgame oracle would
  still be useful for offline regression tests with known rule-50 state.
- [Build options](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/Makefile),
  SIMD kernels, memory locality and the chosen executable matter. The
  generic and AVX2 Stockfish binaries produced substantially different
  rates on the same processor. Large-page, NUMA and shared network
  infrastructure have no demonstrated priority on this desktop.
- [Stockfish's contribution process](https://github.com/official-stockfish/Stockfish/blob/sf_18/CONTRIBUTING.md)
  requires functional changes to be tested on Fishtest. Its CI separately
  checks builds, search signatures, legal positions and runtime behaviour.
  For Forklift, retain short correctness and cost gates, then run matched
  games only for credible survivors. Freeze the primary outcome and
  stopping rule first. Keep rejected experiments accessible.

### Source map

Names below refer to [the pinned release tree](https://github.com/official-stockfish/Stockfish/tree/sf_18/src).
Stems include implementation and header files where both exist. The
[inventory](../../research/experiments/2027-01-01-sf18-inventory.json) gives exact
paths and covers licences, metadata, contributor records and configuration.

| Layer | Files or directories | What they control |
|---|---|---|
| Startup and interface | `main`, `engine`, `uci`, `ucioption`, `score`, `tune` | Option lifecycle, engine state, UCI commands, score display and tuning controls |
| Rules and position | `types`, `bitboard`, `position`, `movegen`, `perft` | Piece representation, attacks, reversible state, repetition, legality and counting legal move trees |
| Search | `search`, `movepick`, `history`, `tt`, `timeman`, `syzygy/tbprobe` | Ordering, pruning, bounds, search memory, deadlines and exact endgames |
| Evaluation | `evaluate`, `nnue/network`, `nnue/nnue_architecture`, `nnue/nnue_common`, `nnue/nnue_misc` | Network loading, output, selection and diagnostics |
| Neural computation | `nnue/features/`, `nnue/layers/`, `nnue/nnue_feature_transformer`, `nnue/nnue_accumulator`, `nnue/simd` | Feature changes, refresh, vector operations, affine and activation layers |
| Execution and memory | `thread`, `thread_win32_osx`, `numa`, `memory`, `shm`, `shm_linux`, `misc` | Worker lifetime, platform integration, network sharing, alignment, allocation and utility functions |
| Distribution and tests | `benchmark`, `Makefile`, `incbin/`, `scripts/`, `tests/`, `.github/` | Architecture detection, weights, embedded data, signatures, instrumented tests, compiler matrices and release artifacts |

## Order of work

| Priority | Experiment | Difficulty | Evidence to decide |
|---|---|---|---|
| 1 | Independent workers with one owner of the final move | High | Directly measured idle time. Test solution speed, missed deadlines and equal-clock play |
| 2 | Stalemate guard for bare kings | Low | Reproduced error. Require correct draw, mate and escape controls with negligible time cost |
| 3 | Static evaluation reuse and deferred move generation, tested separately | Medium | Count avoided evaluations and generated moves, then verify identical fixed-depth results |
| 4 | Sample incorrect reductions and improve one selector | High | Held-out tactical errors per unit time, followed by paired games |
| 5 | Attack and defence features with a matched control | High | Generalisation, incremental correctness, equal-time strength and cost on the host CPU |

The first item directly targets multi-thread play. For a one-thread
tournament, start with the correctness and reuse experiments. A research
question worth pursuing is whether the share of time spent on the first
root move predicts when independent helpers beat root splitting. Measure
that predictor on prior completed depths, keep the test positions separate
from tuning, and compare both fixed strategies with an adaptive policy.
This is a falsifiable proposal. Establishing novelty would require a
separate review of prior parallel chess search research.
