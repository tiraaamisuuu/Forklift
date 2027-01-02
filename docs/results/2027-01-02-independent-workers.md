# Independent worker search with R8

On 2 January the six-thread candidate completed depth 10 faster in 27 of
32 positions. Its median paired speedup was **1.5129×**. A subsequent
40-game pilot scored **25/40**. Keep the candidate opt-in. The evidence
does not establish an Elo gain or justify replacing the classical champion.

## Which run counts

The [plan](../../research/experiments/2027-01-01-workers-plan.json) preceded
implementation. The [interruption](../../research/experiments/2027-01-01-workers-interruption.json)
left no usable rows. The new run began at position one with no pooling.
[All 512 rows](../../research/data/2027-01-02-workers.csv) use the recorded
random order. The [record](../../research/experiments/2027-01-02-workers-result.json)
stores the input and output digests, 32 reference moves, summaries, UTC times,
host settings and 20 pairs in candidate White, candidate Black order.

The native UCI executable from `8324011` matched the interrupted attempt's
SHA-256. Runner `7de8e17` had identical engine sources. The pilot manifest's
version labels identify that runner. Both arms used that same executable,
R8 at 100%, 128 MiB and the same clock. The native lifecycle test passed with
and without R8. The existing 54-sample clock test passed on the default
scheduler. The independent path exercised short fallback and cancellation
in the lifecycle test. The desktop had background activity, approximately
1.04 busy logical processors before the screen and 0.74 before the pilot.
These are preflight samples. The computer was neither reserved nor isolated.

## Fixed depth and fixed time

Each pair compares the root split with independent workers at the **same**
thread count. The primary statistic is the median of per-position elapsed
time ratios at depth 10. Intervals use 10,000 paired bootstrap draws.
Timing includes UCI communication and worker creation through join, after
the reset and ready handshake. All depth pairs completed. One-thread
moves, scores, depths and node counts matched on every fixed-depth pair.
Timed comparisons used 350 ms and a fixed 120,000-node Stockfish 18 AVX2
reference. In paired columns the split is listed first.

| Threads | Depth 10 speedup (95% interval) | Faster | Busy CPUs | Million nodes/s | Median depth | Reference matches /32 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.003 (0.990–1.018) | 19 | 0.99 / 1.00 | 0.88 / 0.87 | 12 / 12.5 | 14 / 16 |
| 2 | 0.989 (0.900–1.244) | 14 | 1.26 / 1.99 | 1.02 / 1.26 | 12 / 12 | 17 / 13 |
| 4 | 1.585 (1.288–2.042) | 27 | 1.50 / 3.96 | 1.18 / 2.76 | 12 / 13 | 15 / 15 |
| 6 | 1.513 (1.155–1.996) | 27 | 1.64 / 5.95 | 1.24 / 4.18 | 12 / 14 | 17 / 17 |

At six threads, helpers accounted for 83.3% of timed candidate nodes.
Total work can include duplication. The modes chose the same move on 26
positions. Two moves changed toward the reference, two away and two
between other moves. The two-thread result cautions against extrapolating.
No timed search exceeded the budget by over 10 ms. Six-thread maximum wall
excess was 3.085 ms / 1.844 ms. The native screen passed the prespecified
median above 1 and CPU ratio of at least 4, with no observed safety failure.

## Equal-clock pilot

Cute Chess 1.5.1 ran 40 games at 4+0.04 with six threads per engine,
concurrency two, random UHO 4060 v4 openings, reversed colours and seed
202701034. Resign used six moves at 700 cp, draw eight moves at 10 cp from
move 40. The match finished without early stopping, time losses, crashes,
disconnects or illegal moves. Independent workers scored 19 wins, 12 draws
and 9 losses. Of the 28 decisive games, 27 ended by adjudication.

The 20 openings yielded 0, 4, 6, 6 and 4 pairs scoring respectively 0,
½, 1, 1½ and 2 points. Score **62.5%**, paired percentile interval
**51.25–73.75%** from 10,000 draws of 20 openings with replacement.
The analysis used sorted FENs and the match seed. Those bootstrap details
were selected during analysis. The plan specified resampling whole pairs.
A post-hoc sensitivity check independently reversed the sign of each
nonzero opening margin. Under that exchangeability assumption, 1,232 of
16,384 assignments were at least as extreme in either direction
(`p ≈ 0.075`). The conclusions depend on the method with only 20 clusters.

The pilot compares **configured policies**. Budgets under 100 ms use a
single worker and the PGNs do not identify each fallback. The candidate
also changes aspiration behaviour. Separate those effects before assigning
causality. Use fresh openings and a new power calculation for confirmation.

## Replay

With the [portable environment](../DEVELOPMENT.md#python-and-optional-web-checks),
run `python scripts/worker_study.py`. This reconstructs the original Windows
report byte for byte from the CSV and metadata, checks legal moves and
recomputes the reported screen and paired scores. To verify the original
files, add `--archive E:/Dev/Forklift-Research/matches/r8-workers-20270102-0817`.
That also checks the match manifest, termination log, results and PGN.
The binaries and weights remain external. Verify their digests separately
using the [local protocol](../BENCHMARKING.md#independent-worker-study).

## Aspiration and clock controls

After seeing the pilot, we [specified](../../research/experiments/2027-01-02-worker-controls-plan.json)
an exploratory control at `af752d6`. The [complete data](../../research/experiments/2027-01-02-worker-controls-result.json)
include the contract, ordering, inputs, scores, clocks, and UTC times.
At clean `b8ff93c` a single test-only UCI binary ran all arms on the same
PC, build settings and model as above. The host had approximately 0.35 busy
logical processors before launch. Archive `matches/r8-controls-20270102-0835`
keeps the binary, metadata and original `controls.json`. SHA-256 of the
original is `166f026c2e14d1d399b9cbedac9c2bab228d0df4bc63cebbe23641d7e507efcd`.
The tracked version adds line breaks for review. CI reconstructs the original.

We collected 192 depth-10 searches in 30 seconds including checks and
clock probes. All 32 positions completed both shuffled repeats in all arms.
Each ratio uses elapsed time of the first arm divided by that of the second.
The estimate is the median across positions after taking the median of
two ratios per position. The bootstrap resamples positions, preserving both
repeats. Disagreements count changed best moves among 64 searches per arm.

| Comparison | Median ratio | 95% interval | Faster positions | Different moves |
|---|---:|---:|---:|---:|
| Root split / independent full windows | 1.525 | 1.298–1.924 | 27 | 16 |
| Independent full / independent aspiration | 1.298 | 1.099–1.440 | 26 | 15 |
| Root split / independent aspiration | 1.882 | 1.679–2.106 | 30 | 16 |

Root splitting used 8.16 million nodes and 1.73 busy CPUs across fixed-depth
runs. Independent full windows used 14.62 million and 5.33. Independent
aspiration used 11.89 million and 5.50 with 447 leader re-searches.
Full windows retain principal variation search. The second contrast isolates
the aspiration policy within the team. Other differences include shared
table access, move ordering, history state and scheduling. The ratios
are separate medians. Do not multiply them or pool these repeats with
the initial screen. Reusing the same positions limits generalisation.

One-thread checks on four positions reproduced the pilot executable's
moves, nodes, scores and depths in all three modes. A 99 ms fixed move
used one worker, 100 ms used six. Under simulated equal clocks with
40 ms increment, every 4000, 1750 and 900 ms sample used six. Three of
four at 500 ms fell back. All 100 and 50 ms samples used one. Dispatch
depends on the calculated hard limit. Recorded soft limits reflect the
final allocation, including any extensions. This
grid cannot recover how often fallback occurred in the pilot games.

Replay in a portable checkout with
`python scripts/worker_controls.py --read research/experiments/2027-01-02-worker-controls-result.json`.
For a new hardware run only, use the [native setup](../BENCHMARKING.md#prepare-the-test-pc)
at `b8ff93c`, build `cmake --build build-workers --config Release --parallel 2 --target worker-controls`,
and supply the archived pilot executable as `$baseline`. Use a fresh output.

```powershell
python scripts/worker_controls.py --engine build-workers/Release/worker-controls.exe --baseline $baseline --network $net --output $output
```
