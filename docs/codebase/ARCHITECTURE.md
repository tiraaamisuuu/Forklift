# How a move is chosen

## Architectural style
Most chess logic is in C++ headers exposed by `chess_core.hpp`. UCI,
diagnostics and the desktop are separate executables. The web bridge
drives an engine process.

## System flow
1. `runUCILoop` creates Zobrist keys, attaches them to the board and
   initializes the evaluator, search state and position history.
2. `position` applies a FEN or move list. `go` sets a deadline, copies the
   board and history, and starts a search thread.
3. `searchBestMove` dispatches one-thread search, root splitting or opt-in
   independent workers. Search makes and undoes moves, probes a transposition
   table (TT) and evaluates through the configured evaluator.
4. UCI reports the completed score, work and legal principal variation.
   The root move anchors the line. `stop` signals cancellation and joins.

## Responsibilities
`board.hpp` owns legality and reversible state. `chess_types.hpp` defines
moves, Zobrist state and TT storage. `time_management.hpp` chooses clock
budgets. `search.hpp` owns search policy. `evaluation.hpp` selects the
classical or NNUE path and `nnue.hpp` implements quantized inference.

## Reused patterns
Search scratch space is reused by active call depth. Helpers keep private
histories and accumulators. One shared TT carries information across
workers. The independent leader advances the generation once per search
and owns the returned score and move.

## Architectural risks
Test repetition, hard stops and hash or model changes across searches.
A helper's interrupted work contributes to throughput. Only a completed
leader iteration can determine the reported score. See [risks](CONCERNS.md).

## Evidence
- [UCI dispatch](../../src/uci.cpp), [core includes](../../src/chess_core.hpp) and [search](../../src/search.hpp)
- [Evaluator](../../src/evaluation.hpp), [NNUE](../../src/nnue.hpp) and [core regressions](../../tests/core_tests.cpp)
