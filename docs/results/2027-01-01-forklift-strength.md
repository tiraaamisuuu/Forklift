# Forklift joint training, search cost and playing strength

The October study completed. R8 is the leading experimental candidate for
further testing. Unrestricted Stockfish 18 won the short external match 12–0.
The classical default and the previously approved shared model remain available.
There was no match with a Magnus bot.

## Local build and play

On Windows, build the UCI binary with CMake. This particular configuration
requires AVX2 on the machine that runs the executable.

```powershell
cmake -S . -B build-study -G "Visual Studio 18 2026" -DCHESS_BUILD_GUI=OFF -DBUILD_TESTING=ON -DCHESS_NATIVE_ARCH=ON -DCHESS_ENABLE_IPO=ON
cmake --build build-study --config Release --parallel 3
ctest --test-dir build-study -C Release --output-on-failure
cmake --build build-study --config Release --target nnue-cost nnue-cost-reference
```

The two local files below come from seed 202610161. Git excludes them.
The launcher checks each SHA-256 before starting the server at 127.0.0.1
on port 8766. The web backend probes UCI loading and applies 100% NNUE.

| Local file relative to the checkout | Windows command |
|---|---|
| `networks/joint-direct-202610161/joint-direct.nnue` | `.\Play-Forklift.cmd` |
| `networks/joint-r8-202610161/joint-r8.nnue` | `.\Play-Forklift-R8.cmd` |

Add `-CheckOnly` to verify the executable and selected model without
opening the browser. Both profiles passed the [web smoke test](../../tests/joint_web_smoke.py)
with a legal reply after 1.e4. A UCI client can instead set EvalFile to the
desired absolute path, NNUE Weight to 100 and Use NNUE to true.

## What training achieved

The [four-arm record](../../research/experiments/2027-01-01-joint-study.json)
was recovered from the run completed on 16 October 2026 on an RTX 3070.
Two seeds each saw the same five million training positions for two epochs
per architecture. That is 40 million presentations across four runs. All
selected epoch two. The run took 1,084 seconds. All 16 recorded C++ score
checks matched. The direct network reads the 256-unit representation for
each side. R8 adds a learned correction from eight extra units.

| Seed | Validation Brier reduction, direct vs source | Further reduction, R8 vs direct | Diagnostic direct | Diagnostic R8 |
|---|---:|---:|---:|---:|
| 202610161 | 2.223% | 1.833% | 0.0096250 | 0.0094524 |
| 202610162 | 2.223% | 2.086% | 0.0096254 | 0.0094286 |

Lower Brier scores indicate smaller squared errors in predicted outcomes.
The quantized source scored 0.0098439 on the 32,000 diagnostic positions.
The parent validation set had previously informed checkpoint selection.
These results need independent replication.

The new RTX 4070 Ti ran the [material projection experiment](../../research/experiments/2027-01-01-material-projection-result.json)
using CUDA in 25.14 seconds. We fitted a global linear approximation to
the R8 correction, then four approximations by material count, on the same
250,000 rows per seed. On a separate 32,000-row diagnostic sample the four
groups reduced Brier by 0.0000154 versus the global approximation. They
increased it by 0.0001072 versus trained direct, with a whole-game 95%
bootstrap interval of +0.0000801 to +0.0001348. Both seeds missed the
[acceptance rule](../../research/experiments/2027-01-01-material-projection-plan.json).
The material model stays offline. Search and all matches used the CPU.

## How much search changed

The [paired timings](../../research/experiments/2027-01-01-search-cost.json)
compare native Release builds with link-time optimisation against 21f9ffb
on a Ryzen 9 5900X. The host was shared with interactive work. These are
exploratory measurements at below-normal process priority. Run
`scripts/benchmark_legalgen.py` with `--exploratory-reference-commit`,
`--source-commit`, both tools binaries, host description, verified shared
model, UHO 4060 v4 and seed 20270101. Each binary had a warmup, then seven
alternating paired timings. Each search used one thread, 128 MiB and the
default pruning settings. All 20 positions matched on move, score, depth,
nodes, quiescence nodes and exported counters in both evaluation modes.
Those checks cannot prove identical internal traversal.

| Revision vs 21f9ffb | Median NNUE time change | Faster NNUE pairs | Median classical time change |
|---|---:|---:|---:|
| 3b8d870, tactical generation and reuse of static and exchange scores | +1.69% | 3/7 | −14.36% |
| 0acf55c, also vectorized accumulator updates and packed AVX2 output | −27.64% | 7/7 | −7.85% |

The primary four-position suite used depth 12. A median paired time ratio of
0.724 means 38.2% greater throughput at fixed work. The 16 extra depth-10
openings took 4,235 ms in total on the reference and 3,205 ms on 0acf55c
with NNUE. These numbers measure the verified model. The two comparisons
ran at different times. Subtracting them cannot isolate the AVX2 contribution.

### R8 cost

Revision 7f383f0 reorders weights at load time and shares clipped activations
between the direct output and eight residual rows. Eligibility requires the
existing integer range checks, AVX2 and a compatible width. Wider sums,
other residual widths and portable builds retain fallback paths.

The [measurement script](../../scripts/nnue/joint_search_cost.py) makes a
temporary R8 network with the direct transform and zero final correction
weights. It performs the extra arithmetic while preserving the direct score.
It also measures the actual R8 network with its own search decisions. Seven
rotating trials per variant at depth 12 gave the following [results](../../research/experiments/2027-01-01-fused-cost.json).

| Median elapsed time relative to trained direct | Before fusion | After fusion |
|---|---:|---:|
| Same scores and search counts, extra arithmetic only | 1.225× | 1.047× |
| Trained R8 including changed search decisions | 1.355× | 1.147× |

Both real networks kept the same depth-12 results across builds. Cached
output alone still cost 2.710× direct after fusion. Scores for both models
matched the scalar reference on 256 positions. That isolated output test
and the full search timings answer different questions.

## Playing evidence

The [October plan](../../research/experiments/2026-10-16-nnue-joint-followup-protocol.json)
specified seed 202610161 and an isolated inference cost ceiling of 1.15×.
The original R8/direct cached output ratio was 9.185×. The direct model
therefore played the [96-game screen](../../research/experiments/2027-01-01-joint-screen.json)
against verified shared V1 on the same frozen binary from 21f9ffb. At
10+0.1 over 48 reversed openings it scored 38 wins, 35 draws and 23 losses,
or 57.81%. Resampling 48 opening pairs 10,000 times gave a 95% interval
of 48.96–66.15%. Even play remains plausible. No technical failures occurred.

### A separate equal-time R8 comparison

The drop in full-search overhead motivated a [new plan](../../research/experiments/2027-01-01-fused-match-plan.json)
frozen in 6946471. The [result](../../research/experiments/2027-01-01-fused-match-result.json)
uses one 7f383f0 executable for both sides, NNUE weight 100, one thread,
128 MiB, four simultaneous games, 5+0.05 and 40 reversed openings. R8
scored **29 wins, 32 draws and 19 losses** against trained direct, or 56.25%.
Resampling whole opening pairs 10,000 times gave a 95% interval of
46.875–65.0%. R8 scored 63.75% as White and 48.75% as Black. All 80 games
completed without a technical failure. These comparisons used different
clocks, builds and opponents. The score differences cannot be added.

R8 merits an independent comparison against the protected shared V1
baseline on the same AVX2 binary with fresh paired openings. The next
training priority is to measure how much a stronger teacher changes labels
on hard positions versus a random control with the same actual compute.
Neither internal comparison establishes a gain at the 95% level.

### Stockfish 18

The [external match](../../research/experiments/2027-01-01-sf18-anchor.json)
used Forklift 3b8d870 with trained direct, six reversed openings, 5+0.05,
one thread and 128 MiB per engine. Stockfish used skill 20 and no strength
limit. All 12 games ended by adjudication with no time forfeits, illegal
moves, crashes or disconnects. A sweep cannot estimate a finite Elo gap.
The AVX2 build and R8 did not play this match.

We used [one decision per loss](../../research/experiments/2027-01-01-sf18-decisions.json)
to identify failure modes. The first filter of at most +100 cp for Stockfish
before a swing left three games without a candidate. We expanded the window
to +200 cp before re-analysis. For each game we picked the largest increase
between consecutive Stockfish turns and restored the starting FEN and move
history. Forklift 0acf55c searched to depth 11 with each network. Stockfish
searched to depth 15 and re-ranked the union of its preferred move, the game
move and the three alternatives using restricted MultiPV.

| Choice | Top ranked including ties, out of 12 | Median gap from top, cp |
|---|---:|---:|
| Played under the clock | 0 | 85 |
| Verified V1 | 4 | 35 |
| Trained direct | 5 | 13 |
| R8 | 9 | 0 |

In game seven Forklift played 12.Rxe7+, evaluated at −237 cp in the
recheck. R8 and Stockfish preferred 12.Rxd7, evaluated at +17 cp. Direct
chose 12.h3 at −110 cp. These are finite-depth estimates in positions
selected for poor play. Keep them as regression examples, outside any
unbiased generalization or strength test.

## Teacher data reliability

The [replay pilot](../../research/experiments/2027-01-01-rift-replay.json)
reconstructed 382 states from the 96-game PGN, including the recorded
history after each opening FEN. Earlier history is unavailable. The pool
contained 290 candidates and 92 holdout states. Random selection requested
16 separate Stockfish 18 queries of 20,000 nodes each. Strict mode stopped
at the second query on a bounded score after 40,043 reported nodes.
An explicit fresh run of that same frozen plan with `--quarantine-bounds`
charged 320,288 actual nodes and excluded 10 bounds, leaving six usable
centipawn scores. No score was imputed. Neither run trained a network.
Measure exact-label yield and actual cost before comparing data-selection
policies. Whole games and effective inputs must be isolated across splits.

## Reproduction and limits

The [study](../../research/experiments/2027-01-01-joint-study.json) records model,
sample and tool hashes. [Paired analysis](../../scripts/nnue/joint_screen.py)
checks the PGN totals and opening colours before resampling. The native
search measurements and matches were run on a shared Windows computer.
Timings and very short games are sensitive to scheduling and background load.
The toolchain, hashes and settings in each run record distinguish the
different revisions used during the session. The full training corpora,
networks, local executables and PGN files are outside Git. The JSON copies
are formatted for reading, so raw file hashes refer to the original artifacts.

The final native CTest suite passed 16/16. The six relevant Python suites
passed 44 tests across the paired benchmark parser, joint screen, material
projection, replay collector, teacher executor and loss/control diagnostics.
The independent local web smoke test also passed for both models.
