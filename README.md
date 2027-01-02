# Forklift

Forklift is a high-performance C++17 chess engine combining modern alpha-beta
search with classical and custom trainable NNUE evaluation. The project includes
a local chess interface, UCI support, CUDA/PyTorch training, Stockfish teacher
labelling, incremental NNUE inference, and reproducible strength testing.

`C++` · `UCI` · `NNUE` · `CUDA / PyTorch` · `SFML`

## Highlights

- Iterative-deepening alpha-beta/PVS with transposition tables, quiescence,
  null-move pruning, LMR, aspiration windows, SEE and history-based ordering
- Correct legal move generation with castling, en passant, promotion,
  repetition and rule-draw handling
- Standalone UCI engine plus a responsive local web interface for PvP, PvC,
  CvC, external engines, live analysis and game export
- Minimalist SFML desktop app with smooth piece motion, original move sounds,
  live search telemetry and manual or position-aware automatic time limits
- Optional versioned HalfKP NNUE with quantized C++ inference and incremental
  per-ply accumulators
- Resumable Stockfish labelling from streamed Lichess `.pgn.zst` archives and
  CUDA training with exact Python/C++ export verification
- Perft, deterministic core tests, CI, fixed-position benchmarks, paired
  opening matches, Stockfish calibration, and a frozen-champion SPRT gate

## Performance

All figures below are documented development measurements. The Stockfish
ladder is a qualified local-pool calibration rather than a universal or human
Elo claim. Full hardware, commands, commits and uncertainty are preserved in
[`docs/results/`](docs/results/).

The [R8 pilot at 10+0.1](docs/results/2027-01-01-r8-rating.md) scored
64 wins, 16 draws and 64 losses across three Stockfish 18 settings.
Its estimated 50% crossing was **2603** with a paired 95% interval of
2510.5–2660.0. A second fit gave 2550. These 144 games used the experimental
R8 model. The larger historical ladders below used earlier builds.

The [Stockfish 18 source review](docs/results/2027-01-01-stockfish-18-audit.md)
found that Forklift spent 78.4% of elapsed time searching the first move
alone across 12 six-thread searches. It includes the CPU measurements,
an optional timing tool and a plan to test independent search workers.

| Measurement | Result | Interpretation |
|---|---:|---|
| Stockfish 18 calibration, 4,200 paired `30+0.3` games | approximately 2503 | Bracketed by 50.4% at 2500 and 43.3% at 2550; timeout-excluded sensitivity is exactly 2500 |
| Stockfish 18 calibration, 1,200 paired `10+0.1` games | approximately 2321.5 | Interpolated 50% crossing in this hardware-, opening- and time-control-specific limited-strength pool |
| v1 vs `v0.4.0`, 400 paired `10+0.1` games | `299–18–83` | 85.1%, +303.0 +/- 37.1 Elo, 100% LOS; release strength gate passed |
| Depth-10 search work | 270,343 → 186,618 nodes | Qsearch SEE pruning plus continuation history; changed tree |
| Incremental null move | 5,108 → 4,951 ms | 3.1% median reduction with identical tree |
| Incremental NNUE accumulator | 13,457 → 46,010 median NPS | 3.42× over full accumulator rebuild on the same smoke network |
| Six-thread root search | 1.51×–1.68× benchmark throughput | No proven playing-strength gain; one thread remains default |

The retained qsearch SEE change scored `38–28–34` in its 100-game diagnostic.
Continuation history scored `37–31–32` and remains provisional pending a
slower, longer match. Pawn correction history and a selection-scan move picker
were rejected after neutral or negative measurements.

![Forklift v1 release match results](docs/assets/release-strength.svg)

### Calibrated strength and informal game review

The slower confirmation campaign and its extensions completed 4,200 games at
`30+0.3`. Forklift scored 50.4% (`274-57-269`) against Stockfish 2500 and 43.3%
(`236-48-316`) against 2550, placing the interpolated 50% crossing at
approximately **2503** in this pool. The 2550 rung had zero technical
failures. Six Stockfish-side timeout results at 2500 favoured Forklift;
excluding them gives an exactly level `269-56-269` and a conservative
sensitivity estimate of **2500.0**. The defensible shorthand is therefore
approximately **2503 local-pool Elo** under this exact contract.

![Forklift slow-control Stockfish calibration curve](docs/assets/stockfish-calibration-slow.svg)

Forklift completed a 1,200-game Stockfish 18 limited-strength ladder at
`10+0.1`. It scored 56.5% against the 2200 rung and 45.8% against 2400, placing
the interpolated 50% crossing at approximately **2321.5** in this exact local
pool. All six rungs completed with zero crashes, time forfeits, illegal moves,
or disconnects. This is the project's first reproducible strength estimate,
but it is not an official FIDE or Chess.com rating and should travel with its
hardware, opening suite, time control, sample size, and uncertainty.

![Forklift Stockfish calibration curve](docs/assets/stockfish-calibration.svg)

One manually relayed game against Chess.com's Magnus Carlsen bot received a
Chess.com game review of **90.6% accuracy**, a **2750 single-game performance
rating**, and **zero misses or blunders** for Forklift. The bot side received
96.4% and 3000. Those figures describe one game. Use the controlled matches
and local Stockfish ladders above for strength estimates.

## NNUE

The new shared-feature candidate won two clean 400-game screens: approximately
+83 Elo versus the original NNUE and +104 versus classical at 30+0.3. These are
local relative estimates, not an absolute rating. Independent-seed and longer
time-control confirmation precede any default change.
[Experiment and results](docs/results/2026-09-12-nnue-feature-sharing.md).

The custom `HalfKP-v1` pipeline turns licensed game archives into deterministic,
game-disjoint datasets, labels sampled positions with Stockfish, trains on
CUDA, quantizes the network, and verifies exact C++ predictions before match
testing. It supports target-sized generation, cross-machine shard merging,
feature-coverage audits, teacher-budget comparisons and sliced validation
errors.

The first production experiment retained five million Stockfish-18-labelled
training positions and 616,632 game-disjoint validation positions from the
July 2026 Lichess CC0 archive. It covered 92.5% of the HalfKP inputs, passed
quantization and exact C++ verification, and completed a 400-game match without
technical failures. The fixed 256-wide network still lost decisively to the
classical evaluator and was rejected. A WDL objective and configurable hybrid
evaluation improved the diagnostic results but did not establish a strength
gain, so classical evaluation remains the default.

![NNUE v1 offline and playing metrics](docs/assets/nnue-research-baseline.svg)

The mismatch between strong-looking offline percentages and weak match play is
now preserved as a research baseline. The backburner
[research notebook](research/README.md) records machine-readable results,
candidate hypotheses and a reproducible figure generator without treating an
eventual paper as a current development priority.

## Quick start

For Windows, download
[`Forklift-1.1.0-Windows-AMD64-GUI.zip`](https://github.com/tiraaamisuuu/Forklift/releases/download/v1.1.0/Forklift-1.1.0-Windows-AMD64-GUI.zip),
extract it, and run `bin/Forklift.exe`. The archive includes the required SFML
and OpenAL runtime files.

Launch the local web interface:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_web_gui.ps1
```

On macOS/Linux, use `scripts/run_web_gui.sh`. The launcher creates its isolated
Python environment, builds the headless engine when necessary, and opens the
local interface.

To explicitly start with the checksum-pinned, strength-tested shared NNUE
(model installation required), use `scripts/run_verified_nnue_web.ps1` on
Windows. Add `-Native` for the tested AVX2+IPO build on a compatible PC.
Classical remains selectable; ordinary launchers and release defaults are
unchanged. See [verified model setup and local performance](docs/NNUE.md#verified-shared-model-in-the-web-ui).

For the experimental R8 profile, see [independent workers in the web board](docs/DEVELOPMENT.md#independent-workers-in-the-web-board).
The opt-in launcher displays the actual worker count in Analysis.

Build the Forklift desktop app with SFML 2.6 available:

```powershell
cmake -S . -B build-gui -DCHESS_BUILD_GUI=ON -DBUILD_TESTING=ON `
  -DSFML_DIR=C:\path\to\SFML\lib\cmake\SFML
cmake --build build-gui --config Release --parallel
.\build-gui\Release\Forklift.exe
```

The desktop app includes smooth piece motion, original sound cues, live search
telemetry, and manual or position-aware automatic time controls.

For headless builds, use the [portable setup](docs/DEVELOPMENT.md#portable-headless-setup)
and [test matrix](docs/codebase/TESTING.md). They cover Linux, macOS and
Windows without requiring a GPU, SFML or a trained model.

## Documentation

- **[Technical Wiki](wiki/Home.md)** — architecture, search, evaluation, NNUE,
  building, testing and development workflows
- [NNUE training and promotion](docs/NNUE.md) — exact production commands
- [Benchmarking and strength testing](docs/BENCHMARKING.md) — paired matches,
  calibration and SPRT
- [Development guide](docs/DEVELOPMENT.md#development-environment-verification) — local and cloud setup
- [Repository map](docs/codebase/STRUCTURE.md) — entry points, architecture, tests and dependencies
- [Current roadmap](docs/ULTIMATE_ROADMAP.md#current-handoff) — evidence, open decisions and next steps
- [Research notebook](research/README.md) — compact evidence, research questions
  and reproducible figures for possible future academic work
- [Experiment reports](docs/results/) — methods, outcomes and limitations
- [Artifact policy](research/DATA_POLICY.md) — what belongs in Git and how to transfer results

The Wiki source is versioned in this repository and mirrored to the project's
GitHub Wiki, so documentation changes remain reviewable with the code.

## Roadmap

The [six-thread worker study](docs/results/2027-01-02-independent-workers.md)
measured a 1.51× median speedup to depth 10 over the existing root split.
Independent workers scored 25/40 in a short paired pilot and remain opt-in. The
[frozen champion](research/champion.json) remains the classical one-thread
baseline. See the [active roadmap](docs/ULTIMATE_ROADMAP.md#current-handoff)
for the next experiment, its decision criteria and longer-term research.
