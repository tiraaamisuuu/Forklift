# Development Status

Start with the [active roadmap](ULTIMATE_ROADMAP.md#current-handoff),
[setup commands](#development-environment-verification) and
[repository map](codebase/STRUCTURE.md). Current priorities live in one
place. The dated notes below describe what was known at the time.

## Repository state

The shipping baseline, protected champion and experimental branches serve
different purposes. Consult [the registry](../research/champion.json) for
promotion comparisons. The [shared V1 confirmation](NNUE.md#verified-shared-model-in-the-web-ui)
completed after the October restart. The [parallel worker study](results/2027-01-02-independent-workers.md)
completed in a fresh run, excluding the partial attempt.

### Historical engineering log

Verified local NNUE access/build screen (2026-10-15): the web UI can now opt
explicitly into the checksum-pinned confirmed shared V1 model, with a launcher,
startup-profile selection and classical opt-out. Both real-engine HTTP smoke
modes and 12 profile fixtures pass. Native+IPO used about 7.25% less paired
depth-12 time than portable in a three-pair local screen; all 22 trees match
and all 14 native+IPO CTests pass. This is not an Elo result or a global/default
release change; approved weights are staged locally, not distributed by Git.
See [usable profile, validation and limits](results/2026-10-15-verified-nnue-local-profile.md).

Matched head study (2026-10-15, machine available): an audited GPU cache and
two-seed direct/R4/R8 study completed with 250k training, 32k validation and
32k diagnostic-test positions. Every arm received 20 epochs / 2,460 updates.
Residual validation gains averaged only 0.69%/0.70%, below the frozen 1% screen;
paired game-cluster test intervals include zero, including integer exports.
No residual promotion or conditional matches. Cache creation took 29 seconds;
the complete six-arm study 60 seconds. A separate compact stack experiment
failed its speed screen and was reverted, preserving expanded tests and raw
negative evidence. See [protocol and full outcome](results/2026-10-15-nnue-head-study.md).

Residual inference optimisation (2026-10-15): clip-once reuse and per-row
overflow-certified SSE2 reduce R4/R8 fixed-depth elapsed time by 49.56%/64.35%
against the old residual implementation in a three-pair shared-host pilot.
All 24 runs have identical trees; new median costs are 1.09x/1.21x direct,
not an Elo result. All 14 CTests pass, with 57,888 residual oracle comparisons,
focused Windows ASAN and 56 export-integration comparisons. A nine-second,
CPU-one-thread real-label pilot trained just eight head updates per arm;
differences from the equally trained direct control were negligible. No GPU,
matches, default change or model promotion. See the
[implementation, evidence and limits](results/2026-10-15-nnue-residual-simd.md).

Bounded validation (2026-10-15): following explicit ten-minute permission, the
Release build passed all 13 CTests and 70 CPU-only Python checks. New integration
fixtures passed 56 exact Python/C++ scores across exported models and tiny
artificial-data training/resume, retaining frozen-transformer weights and
provenance. Focused Windows ASAN residual check passed. The existing shared V1
confirmation now passes all 61 evidence checks and matches four stored scores
on the current build. No default/release change, production V2 training or new
strength result follows from these correctness checks. See the
[validation record](../research/experiments/2026-10-15-nnue-v2-validation.json).

The initial bounded cost pilot found a material blocker: zero-output R4/R8 heads took
2.09x/3.17x direct elapsed time on identical depth-10 trees. This is not a strength
result. Keep residual V2 experimental and optimize its scalar work before
production training; no default was changed. The later optimisation above
substantially reduces this overhead without establishing residual strength.

NNUE architecture implementation (2026-10-15, original source-only stage): an
optional tiny residual head now has Python training/export and versioned V2
C++ integer inference, preserving the direct V1/default path. Strict warm starts
and frozen-transformer pilots, source-artifact protection, and deferred C++/
Python fixtures are implemented. Only source syntax/static review/whitespace
checks ran; no build, test, trained V2 network, speed or strength result exists.
See the [residual-head implementation contract](results/2026-10-15-nnue-residual-head.md).

NNUE preparation (2026-10-15, no compute workloads): the saved fresh long
confirmation summary is complete: 589 wins / 270 losses / 341 draws in 1,200
`90+0.9` games, reported +94.6 +/- 17.0 relative Elo versus classical, with zero
recorded technical failures. This session only read the small summary; raw
evidence, hashes and runtime loading were not re-verified and no default was
changed. The [v3 design](../research/designs/2026-10-15-nnue-v3.md) records next
steps and the explicit gaming-time resource boundary. A cheap trainer guard
rejects duplicate/cross-split resolved dataset paths, and new manifest metadata
no longer assumes supplied shards prove game disjointness. New tests are
written but deferred; no builds, tests, Torch/CUDA, dataset scans, teacher
searches, training or matches were started.

Inference/research milestone (2026-10-13): load-time-certified narrow output
arithmetic and exact baseline SSE2 reduction deliver +23.25% median paired
NNUE search throughput against the current int64 reference, with identical
depth-12 trees across 20 runs. This is preliminary shared-host timing, not Elo.
All six CI jobs pass for the measured source. The RIFT teacher-allocation
hypothesis now has a runnable, leakage-aware standard-library planner and 44
tests; no deep-label/training job or strength gain is claimed. See the
[certified output result](results/2026-10-13-nnue-certified-output.md) and
[research contribution ledger](../research/CONTRIBUTIONS.md).

Research implementation (2026-10-13): Proof-Budgeted Singular Search (PBSS)
adds an optional per-worker admission quota based on measured verification
work, with unrestricted behavior retained at budget 0. This is an original
Forklift design hypothesis, not established scholarly novelty or strength.
In-flight cancellation and multiworker activation now have persistent tests.
See [PBSS design and preregistered diagnostic grid](../research/designs/2026-10-13-proof-budgeted-singular-search.md).

Search implementation (2026-10-13): a conservative singular-extension prototype
now verifies alternatives to a trusted legal TT move and grants one extra ply
when they fail below its threshold. Excluded-root TT/history isolation,
per-line limits, abort restoration, and NNUE incremental/rebuild parity pass.
Real-network depth-10 parity and parallel activation also pass, along with
all six cross-platform CI jobs. The depth-12 pilot adds 34.36% main nodes
with NNUE; that extra work is not yet a strength gain.
It is opt-in (`Singular Extensions=true`, benchmark `--singular`) pending
equal-time strength evidence. See
[singular-extension design and diagnostics](results/2026-10-13-singular-extensions.md).

Inference update (2026-10-13): non-king NNUE moves now fuse the accumulator
copy and feature deltas into one write per lane, including capture, promotion
and en passant. Expanded full-rebuild parity checks pass at widths 1 through
1,024, and the real-network fixed-depth tree matches the previous executable.
Ten paired depth-12 timings showed a 16.96% median time reduction (about 20.5%
higher paired throughput) under concurrent match load; all six CI jobs pass.
Idle-host replication is still needed, and no Elo gain is claimed. The running
confirmation uses its unchanged frozen binary. See
[fused accumulator work](results/2026-10-13-nnue-fused-updates.md).

Interruption audit (2026-10-12): the September 27 long-control coordinator is
absent; it stopped with 387 logged games and 389 completed PGN records. The
complete 800-game stage remains valid, but the partial long stage is excluded
from promotion. Coordinator heartbeats now distinguish live runs from stale
`running` metadata in the verifier and dashboard without altering raw evidence.
See [interruption audit and recovery](results/2026-10-12-nnue-interruption-recovery.md).
The user paused the recovery at 676 games, then requested continuation. A new
full 1,200-game restart is preregistered with seed `202610121`, preserving and
excluding the paused sample and reusing only the verified complete short stage.
That restart is now running from clean runner commit `a88fe68`; its workflow
smoke completed without technical failures, and initial provenance checks pass.
Benchmark tools also now match the production ProbCut-off default; explicit
`--probcut` is required for that experiment.

Promotion-gate update (2026-09-27): the fresh shared-NNUE confirmation's first
stage completed all 800 games at `30+0.3`, scoring `415-181-204` (+93.9 +/-
21.7 Elo) with no technical terminations. The separate 1,200-game `90+0.9`
stage is running, so NNUE remains opt-in. A fail-closed verifier now checks the
frozen match contract, binary/network provenance, export agreement, preserved
results, technical cleanliness, and positive lower Elo bounds before reporting
a promotion pass.

Low-clock update (2026-09-27): the repaired 800-game shared-NNUE confirmation
scored +59.6 +/- 20.9 Elo with no crash recurrence, but four time forfeits split
evenly between NNUE and classical blocked the gate. PGN clock reconstruction
showed both evaluators leaking time once below two increments. A new recovery
budget, expanded raw-clock tests, six-process scheduling stress, and a clean
100-game real-search smoke now pass; the full confirmation still must be rerun.
See [low-clock recovery evidence](results/2026-09-27-low-clock-recovery.md).

ProbCut update (2026-09-27): a conservative SEE-filtered implementation reduced
the combined depth-12 fixed-position tree by 5.1% and wall time by 4.8%, but its
first 100-game paired fast diagnostic was statistically flat (`32-35-33`,
-10.4 +/- 56.2 Elo). It remains explicitly disabled by default pending stronger
evidence. See [ProbCut diagnostic](results/2026-09-27-probcut-diagnostic.md).

Reliability update (2026-09-14): Windows confirmed stack overflow in the NNUE
confirmation. Recursive move buffers now use reusable heap frames; Release,
ASAN and failed-game replays pass. Fresh overnight confirmation is required;
the +102 Elo failed-gate result is not promotion evidence. See
[stack investigation and repair](results/2026-09-14-nnue-stack-reliability.md).

NNUE update (2026-09-13): shared piece-square training beat the matched original
NNUE and classical evaluator in two clean 400-game screens (+83 and +104 reported
relative Elo respectively at 30+0.3). A fresh-seed classical replication and
longer-control confirmation are next; classical remains the default pending
confirmation and integration checks. See [NNUE feature-sharing evidence](results/2026-09-12-nnue-feature-sharing.md).

Latest search work (2026-09-11): the staged move picker repeatedly passed the
strength boundary against the frozen champion, but a stack overflow and then
one time forfeit blocked promotion. Stack recursion is bounded; the next
candidate also corrects compounding time extensions and UCI deadline handling.
See [clock investigation and validation](results/2026-09-11-clock-management.md)
for the evidence and current confirmation plan.

- Canonical development and release branch: `main`
- `v1.1.0` is tagged and published with the completed Forklift desktop
  overhaul and an independently verified bundled Windows GUI archive.
- Classical evaluation remains the default.
- The [NNUE guide](NNUE.md) distinguishes confirmed and experimental
  profiles. Model files, environments and match artifacts stay local.
- The August release gates apply to their dated builds. Recheck the
  [current test matrix](codebase/TESTING.md) on every candidate.

## Project goals and non-negotiable defaults

The objective is a correct, materially stronger modern C++ engine with a
repeatable improvement loop for classical search and NNUE. Work should improve
measured strength, efficiency, correctness, training quality, reproducibility,
or project usability.

The following defaults are deliberate:

- C++17 remains the engine language. It provides predictable data layout,
  mature optimizing compilers, direct SIMD/thread control, and an established
  chess-engine ecosystem. A Rust rewrite would consume substantial effort
  without inherently producing more Elo or NPS.
- One search thread remains the default. Root parallelism is safe and improves
  aggregate throughput on this host, but has not yet demonstrated an equal-time
  Elo gain.
- Classical evaluation remains the default. Verified shared V1 is available
  explicitly. Changing a default is a separate integration decision.
- The completed production baseline held HalfKP width at 256 to isolate data
  scale. Future candidates should change one representation or training
  variable at a time.
- Failed experiments remain documented; rejected code should be reverted or
  cleanly disabled.

## Current architecture

### Build targets

- `chess-engine-uci`: standalone UCI engine for GUIs and tournament runners
- `chess-engine-tools`: perft, FEN/evaluation inspection, and fixed-position
  benchmarking
- `chess-core-tests`: deterministic core/search/NNUE tests
- `gui`: minimalist Forklift SFML 2.6 desktop interface when `CHESS_BUILD_GUI=ON`
- `web/server.py`: local web interface and UCI bridge

### Chess core and correctness

The board uses incremental make/unmake state, Zobrist hashing, cached king
squares, bounded stack move lists, legal filtering, and explicit state for
castling, en passant, repetition, halfmove/fullmove counters, and promotion.
Dedicated incremental null moves update only the relevant state and hash.

Tests cover standard six-position perft, randomized make/unmake and hash
invariants, null moves, FEN round trips, SAN, repetition/draw rules, castling,
en passant, promotions, mate-score normalization, transposition-table
collisions, incremental NNUE accumulators, and UCI lifecycle/options.

### Search techniques currently implemented

The engine is well beyond basic minimax and alpha-beta. Its current search
includes:

- iterative deepening with principal-variation search
- aspiration windows around the previous iteration
- quiescence search with delta and SEE-based losing-capture pruning
- transposition table with bound-aware probing and mate-score normalization
- null-move pruning with verification safeguards
- internal iterative deepening/reduction support
- reverse futility pruning, razoring, ordinary futility pruning, and late-move
  pruning
- late-move reductions adjusted by search context
- static exchange evaluation for captures
- MVV/LVA-style capture ordering plus capture history
- killer moves, butterfly history, continuation history, and countermoves
- check/search extensions and draw/mate-distance handling
- time management with configurable move overhead and safe stop checks
- root splitting with a concurrent TT, plus an optional UCI
  `Independent Workers` mode with a persistent helper team

Recursive move ordering now uses a staged picker; the root still uses a full
sort. The earlier selection-scan experiment was rejected. The staged picker
has positive match evidence, with formal champion promotion pending a clean
technical gate as documented above.

### Evaluation

Classical evaluation contains material, piece-square, mobility, pawn-structure,
king-safety, bishop-pair, rook-file, and tapered phase terms. Mobility counting
is allocation-free.

The optional `HalfKP-v1` NNUE backend has a versioned loader, quantized integer
inference, UCI `EvalFile`/`Use NNUE` controls, and a per-ply incremental
accumulator stack. King moves rebuild only the affected perspective. Incremental
and full-rebuild paths are required to produce identical values and search
trees.

### Interfaces and test infrastructure

The local web GUI supports PvP, PvC, CvC, independent engine profiles, external
UCI engines, live analysis/PV, PGN/FEN/JSON export, board flipping, undo,
promotion, and visible radial/status countdowns while an engine is thinking.

The SFML desktop app provides manual time limits and an optional position-aware
automatic mode. Its `eco`, `balanced`, `performance`, and `performance+`
profiles progressively increase the complexity weight and their share of the
user-selected automatic ceiling, which is capped at five minutes per move. The
displayed suggestion is the exact soft search limit; any bounded overrun is
shown as negative time. The app also includes eased piece motion, original
procedurally generated move/capture/check/end cues, corrected whole-machine CPU
telemetry, and a native Forklift Windows icon.

Strength tooling builds committed refs in isolation, uses paired reversed-color
openings through Cute Chess, records binary/opening/configuration checksums, and
emits machine-readable manifests/results. A Stockfish limited-strength ladder
and fixed-position thread-scaling benchmark are also available.

## Development environment verification

### Start or resume work

Use a full Git clone for the champion and revision comparisons. Cloud
checkouts may be shallow. Run `git rev-parse --is-shallow-repository`
and fetch missing history before resolving earlier commits. Use the branch
that contains the handoff until it is merged. The examples assume a shell
at the repository root.

```sh
git clone --branch dev/local-cloud-handoff https://github.com/tiraaamisuuu/Forklift.git
cd Forklift
git status -sb
git worktree list
git log -5 --oneline
git rev-parse HEAD
```

For an existing checkout, skip clone and cd. Inspect status and worktrees,
then `git fetch origin` and compare with the intended remote branch. If local
edits are present, leave them in place and use a new branch in a sibling
directory, for example `git worktree add -b work/worker-tests ../Forklift-worker-tests origin/dev/local-cloud-handoff`.
Do not switch a dirty checkout to main. After integration use `origin/main`
as the base. Build trees contain absolute paths and belong to one checkout.

### Portable headless setup

Install Git, CMake 3.21+, a C++17 toolchain with threads, and Bash on
Linux/macOS or PowerShell with MSVC and a Windows SDK on Windows. SFML,
CUDA, Stockfish and NNUE files are optional for headless work. On Ubuntu
with package installation available, refresh the package lists and run
`sudo apt-get install build-essential cmake git python3 python3-venv`.

```sh
cmake -S . -B build-cloud -DCHESS_BUILD_GUI=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cloud --config Release --parallel 2 --target chess-core-tests chess-engine-uci
ctest --test-dir build-cloud -C Release -R '^(chess-core-tests|uci-smoke)$' --output-on-failure
```

The two-target build supports the two named tests. For the full native
suite, build all default targets first. Keep native CPU flags off for
portable work. Visual Studio selects Release with `--config` and may ignore
`CMAKE_BUILD_TYPE`. Its executables are in `build-cloud/Release/*.exe`.
Single-configuration generators place them directly in `build-cloud/`.

```sh
cmake --build build-cloud --config Release --parallel 2
ctest --test-dir build-cloud -C Release --output-on-failure
```

### Python and optional web checks

Use Python 3.13 as in web CI. On Linux/macOS run the following once per
checkout. Only the small web dependency is needed for the UCI stress
and worker analysis tests. Use `python3` outside the environment if needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r web/requirements.txt
```

On Windows use PowerShell. If activation is disabled, invoke
`.\.venv\Scripts\python.exe` directly wherever the guide says `python`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r web/requirements.txt
```

Use the [test matrix](codebase/TESTING.md) for the commands appropriate to
the change. For interactive use see [Quick start](../README.md#quick-start).
For training use the [separate NNUE environment](NNUE.md#hardware-and-environment).
The October training run used a 3070. The subsequent projection study used
a 4070 Ti. [Hardware history](results/2027-01-01-forklift-strength.md)
matters when comparing timings.

### Independent workers in the web board

Use a source checkout with a [worker-capable build](BENCHMARKING.md#prepare-the-test-pc)
and the locally provisioned R8 file. The published desktop release predates
this experiment. On Windows, the following example assumes the native
`build-workers` tree and `networks/joint-r8-202610161/joint-r8.nnue`.

```powershell
.\Play-Forklift-R8.cmd -IndependentWorkers -Threads 6 -CheckOnly
.\Play-Forklift-R8.cmd -IndependentWorkers -Threads 6
```

For a linked checkout append `-EnginePath $engine -NetworkPath $net`
to both commands using [these paths](BENCHMARKING.md#prepare-the-test-pc).
The launcher verifies the model digest. The check reports the engine
digest and checks UCI options. Only an actual move verifies helper work.
Start a game as White, play e4, open **Analysis** and select **Analyse
position**. The count is actual/requested. A 50 ms budget should show
one worker. A longer search can use the team. The move and analysis have
separate budgets. The API exposes `workers`, `requestedWorkers`,
`helperNodes` and `helperDepth` on the last move and analysis. Missing
telemetry is reported as unavailable.

For a portable test without weights or a Windows launcher, run
`python web/server.py --engine ./build-cloud/chess-engine-uci --threads 2 --independent-workers`.
The flag applies only to the local Forklift executable and its evaluation
profiles. Imported engines retain their own search policies. Use between
2 and 64 threads within the engine's advertised limit. Omitting the flag
preserves normal search. Ordinary launch still selects one thread.

### Moving between machines

Push a small branch commit and record its full SHA, checks run, dirty files
left behind, run status and next command. On the other host fetch, verify
the SHA and rebuild using the same build options. Transfer large evidence
through the [external archive](../research/DATA_POLICY.md), verify hashes
and set local paths explicitly. Cloud machines receive only tracked files
unless artifacts are separately provisioned. Keep Git credentials and
machine-local configuration outside tracked files.

Use the [local benchmarks](BENCHMARKING.md#independent-worker-study) only
when hardware and a run budget are available. Neither local launchers nor
continuous integration should silently start matches or training.

## Current measured evidence

The [current evidence table](ULTIMATE_ROADMAP.md#current-handoff) includes
the January worker and NNUE status. Earlier Windows results from
[V1_RESULTS](V1_RESULTS.md) follow for reference.

- Incremental null move preserved fixed-depth moves, scores, and nodes while
  reducing median depth-10 time by about 3.1%.
- Qsearch SEE pruning reduced the depth-10 tree from 270,343 to 244,274 nodes
  and scored 55% over 100 paired fast games (`38-28-34`, approximately +35 Elo
  with wide uncertainty). It was retained.
- Pawn correction history slowed the benchmark and scored exactly 50% over 100
  games (`34-34-32`). It was reverted.
- Continuation history reduced the same depth-10 tree to 186,618 nodes and
  scored 53% over 100 games (`37-31-32`, approximately +21 Elo with wide
  uncertainty). It is retained provisionally pending a longer test.
- A selection-scan replacement for full sorting was roughly 17.5% slower and
  was rejected before commit.

The first diverse NNUE corpus contained only 158,699 training positions and
covered 29,421/40,960 HalfKP inputs (71.8%). Its network lost decisively to
classical evaluation and was rejected. This diagnoses insufficient data and
coverage; it is not evidence against NNUE.

The production pipeline now supports target-sized generation, progress/rate/ETA,
same-position teacher-budget comparison, streaming feature/distribution audits,
validation RMSE/MAE/sign accuracy with error slices by king square, phase,
material, and teacher magnitude, and checksummed cross-machine merging.

## Research archive

Commit compact plans, summaries and results under [research](../research/README.md).
Follow the [data policy](../research/DATA_POLICY.md) for raw runs, checksums
and transfers. Preserve negative and interrupted results. Keep collection
within the agreed experiment budget.

Run `python scripts/generate_research_figures.py --check` to verify the
published figures against the CSVs. Omit `--check` to regenerate them.
The [open questions](../research/RESEARCH_QUESTIONS.md) and
[RIFT sampling design](../research/designs/2026-10-13-rift.md) are
research proposals. Novelty has yet to be established.

## Prioritized roadmap

The [active queue](ULTIMATE_ROADMAP.md#next-steps-in-order) supersedes the
v1 priorities. The following milestone record preserves earlier decisions.

### Completed v1 milestones

1. **Complete:** the five-million-position, 20k-node production dataset,
   coverage audit, 256-wide CUDA training, quantization, exact C++ verification,
   and 400-game diagnostic.
2. **Decision:** reject the pure network after a 32.5% score against classical;
   WDL/hybrid follow-ups also did not establish a gain.
3. **Complete:** the 400-game `10+0.1` release match scored `299-18-83`
   (85.1%, +303.0 +/- 37.1 Elo, 100% LOS) with zero technical failures.
4. **Complete:** clean Release, C++, Python, perft, UCI, and web gates.
5. **Complete:** Ubuntu, macOS, Windows, sanitizer, and web GitHub jobs pass.
6. **Complete:** merge the v1 line, tag `v1.0.0`, and publish the verified
   cross-platform packages.
7. **Complete:** land the minimalist desktop overhaul with native Windows icon,
   sound, motion, adaptive time profiles, corrected telemetry, packaging, and
   cross-platform CI.
8. **Complete:** run 4,200 paired `30+0.3` calibration games through the 2550
   rung. Scores of 50.4% at 2500 and 43.3% at 2550 bracket the local crossing
   at approximately 2503. Excluding six Stockfish-side timeout results at
   2500 gives a conservative sensitivity estimate of exactly 2500.

The NNUE and release evidence is recorded in
`docs/results/2026-08-21-five-million-nnue.md` and
`docs/results/2026-08-21-v1-release-gate.md`. Classical evaluation remains the
release configuration. The post-release desktop work is recorded in
`docs/results/2026-08-26-forklift-desktop-overhaul.md`, and the slow calibration
and extension are recorded in
`docs/results/2026-08-27-stockfish-slow-calibration.md` and
`docs/results/2026-08-27-stockfish-2450-extension.md`, with the bracket-closing
2500 and 2550 results in
`docs/results/2026-08-28-stockfish-2500-extension.md` and
`docs/results/2026-08-29-stockfish-2550-extension.md`.

The [champion gate](BENCHMARKING.md#serious-acceptance-testing) automates
promotion decisions and records technical failures. The
[legal-feature audit](results/2026-10-16-legality-and-joint-training.md)
found that 2,656 of 3,070 previously unseen HalfKP slots are structurally
impossible. Preserve this distinction when selecting data for future training.

## Release gates

The mainline is ready for a release only when:

- clean Release builds and all C++/Python/web quality gates pass;
- no known chess-rule, make/unmake, hash, TT, NNUE, or UCI regression remains;
- a slower, adequately sized paired test establishes strength over the release
  baseline;
- any default NNUE has separately beaten the classical champion;
- documentation contains reproducible commands and honestly qualified results;
- the worktree is clean and remote `main` contains every intended commit.

## Git and experiment discipline

Keep logical milestones in separate descriptive commits and push them. Never
rewrite published history merely to hide an unsuccessful experiment. A clean
revert plus a result entry is useful engineering evidence. Avoid committing
generated datasets, networks, external executables, virtual environments,
build directories, PGNs, or match artifacts.

For strength changes, a normal cycle is:

```text
implement -> correctness tests -> fixed-depth benchmark
-> short paired diagnostic -> retain/revert -> longer confirmation if retained
```

For NNUE, use:

```text
generate -> audit -> train -> quantize -> exact C++ check
-> classical/champion match -> promote/reject -> preserve manifest and result
```
