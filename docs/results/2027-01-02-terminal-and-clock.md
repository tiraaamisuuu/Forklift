# Bare-king stalemate and clock diagnostics

## Reproduction

The [January audit](2027-01-01-stockfish-18-audit.md#3-a-shared-blind-spot-at-the-search-horizon)
forced 1.Qc7 in a queen ending. From the position after the move, Black
has no legal reply and is outside check. At depth one, a static score
escaped through stand pat or shallow pruning before checking legal moves.

The unchanged worker pilot executable with R8 returned +701 cp on d7c7
and +681 cp on the horizontal reflection. The colour reversals repeated
those scores. The 12 depth-one failures occurred across single, root split
and independent runs with one or two threads requested. Restricting the
root to one legal move caps the split at one worker. No assertion about a
free move choice follows. The native regression produced 108 failing
assertions before the fix, including cached evaluations and narrow windows.

## Change and limits

At `744c3a4` board rebuilds initialise per-side non-king counts. Captures
decrement the captured side, including en passant, and undo restores it
even after a rejected move. Promotions preserve the moving side's count.
The count also replaces scans in null-move eligibility and clock allocation.
A non-checked side with no other piece must have a legal king move before
a static score can be returned. Check evasions retain mate handling. This
guard covers bare kings only. A blocked pawn can also be part of stalemate.

The [native tests](../../tests/core_tests.cpp) include full and null windows,
the maximum ply, mate, king escapes, captures, hashing, material restoration
and the unkeyed FEN path. The [UCI test](../../tests/uci_terminal_tests.py)
uses python-chess for child classification. With six threads requested for
parallel modes, 108 rows per evaluator passed on both portable and native
Windows Release builds. Each run covered 12 mirrored cases, three depths
and three modes. The native R8 web launcher also returned a legal move
after e4 and reported six workers during both play and analysis.

```powershell
python tests/uci_terminal_tests.py $engine --threads 6
python tests/uci_terminal_tests.py $engine --threads 6 --network $net
python tests/uci_clock_regression.py $engine
python tests/uci_clock_regression.py $engine --independent-workers
```

Use the [build and input instructions](../BENCHMARKING.md#prepare-the-test-pc)
with a newly built engine. The worker measurements preceded this change.
There is no strength or speed inference for this fix.

## Windows clock observation

At earlier checkpoint `8343cb0`, [Windows CI](https://github.com/tiraaamisuuu/Forklift/actions/runs/53273275213/job/164978705714)
passed all 16 CTests but missed the clock gate on one sample out of 54.
With two configured threads, repetition zero and 20 ms left, the reader
loop measured 241.943 ms against a 200 ms threshold. UCI reported
`depth 14 score cp 1591 nodes 692 nps 692000 time 1` and `bestmove e7f8`.
The requested budget used the single-worker fallback. The discrepancy
does not identify its cause. No retry replaced that result.

The clock harness retains the same threshold and legal-move check. It
now records elapsed time through command flush, through the output reader
and through dequeue, plus the engine's own integer search time. Scheduling
can delay any stage. The engine timer does not cover the entire path.

On this PC, both 54-sample runs passed with native engine SHA-256
`63f9b7ffc7440cab0a58a433bd9b2027d2df4198f5105f5b2d188ea61ce88f7d`.
At 20 ms left the largest wall times were 1.143 ms (ordinary) and 1.129 ms
(independent). The independent run used one worker in 45 samples and two
in nine. The [original comparison](2027-01-02-independent-workers.md)
describes the host. Archive `matches/clock-regression-20270102-0843` holds
the separate local diagnostics. They do not resolve the CI outlier.

| File | SHA-256 |
|---|---|
| split.json | `e57199c8d87254ce78f00c41933d91657b161aae149b7ea33816c6e06536754c` |
| independent.json | `ae26ca5a3ab3cdcac6a0a7196fee1319e2960f313637f0325c0b07acca88a647` |
