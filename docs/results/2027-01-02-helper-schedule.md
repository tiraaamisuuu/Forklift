# Do staggered helpers visit fewer of the same boards?

[Plan](../../research/experiments/2027-01-02-helper-schedule-plan.json) at
`99432dc`, [all trials](../../research/experiments/2027-01-02-helper-schedule-result.json)
at runner `1868e37` with a clean checkout. The study follows the
[aspiration controls](2027-01-02-independent-workers.md#aspiration-and-clock-controls)
and includes the later bare-king fix. It reuses 32 positions. This is a
new comparison between two independent worker schedules. Both use normal
aspiration, initial move rotations, one leader, five helpers, a shared
128 MiB table, 100% R8 and the same fixed depth of 10.

The existing schedule lets the leader and helper one visit every depth.
Other helpers skip selected intermediate depths from depth three and can
always visit the final one. The control removes only these skips.
The release build has no schedule selection or tracing options.

## Findings

- All 128 timed searches finished. The median of per-position ratios
  (every depth / staggered) was **1.2017×** with a paired 95% bootstrap
  interval of 1.1114–1.3238. Staggering was faster on 25/32 positions.
  The 64 pairs differed on the best move 20 times. Total work fell from
  14,091,152 to 11,959,644 nodes, down 15.1%. CPU seconds per second
  were 5.52 and 5.49. Only staggered workers reported skips, 576 in total.
- All 64 separate trace searches finished. The median paired reduction
  in cross-worker board overlap was **5.50 percentage points** (95%
  interval 3.53–9.76). The two marginal medians were 45.49% and 39.37%.
  The paired difference is computed before taking the median.
- Before collecting, both diagnostic executables in both modes matched
  ordinary UCI moves, scores, depths and node counts at one thread on
  all four control positions. Helpers contributed work at six threads.

For each worker the trace collects a private set of 64-bit position
keys at positive-depth negamax entry, before pruning. The overlap proxy
is one minus the size of the union divided by the sum of the set sizes.
Repeated visits by the same worker count once. Search paths, repetition
context, bounds and remaining depth can differ for the same key. TT hits
can be useful. The tracer also changes thread interleavings. These counts
do not establish that duplicate work was wasted or caused the timing gain.

Each timing position contributes one median over two independently shuffled
pairs. Tracing used one pair per position. Intervals use 10,000 resampled
positions. No incomplete pairs or failed searches were excluded.
The archive `matches/r8-schedule-20270102-0847` preserves the three binaries
and inputs manifest. Original report SHA-256
`01aa15aae15cf1017cedc8fd9d30dc3d5a74fb8e47dfa439991448d6e8758690`.
The Windows host and build flags match the [worker study](2027-01-02-independent-workers.md).
About 0.65 logical processors were busy at preflight. The full run took
about 26 seconds. No matches or training were part of this comparison.

## Reproduce

Portable replay uses `python scripts/helper_schedule.py --read research/experiments/2027-01-02-helper-schedule-result.json`.
To reproduce locally at the recorded revision, follow the [native setup](../BENCHMARKING.md#prepare-the-test-pc),
set `$net` to the pinned model and `$output` to a fresh external file.
Only run the hardware portion during an idle window.

```powershell
cmake --build build-workers --config Release --parallel 2 --target worker-controls worker-trace chess-engine-uci
$bin = 'build-workers/Release'
python scripts/helper_schedule.py --baseline "$bin/chess-engine-uci.exe" --timed "$bin/worker-controls.exe" --trace "$bin/worker-trace.exe" --network $net --output $output
```

Keep scheduling unchanged. Replicate on fresh positions before considering
a separate playing-strength study.
