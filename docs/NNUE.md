# NNUE Training and Promotion

The [joint study and AVX2 follow-up](results/2027-01-01-forklift-strength.md)
cover the completed two-seed training run, paired games, and matching CPU
search results. For local experiments on Windows use `Play-Forklift.cmd`
for the sealed direct network or `Play-Forklift.cmd -Residual` for R8.
Both need the local model files and engine described in that report.

The engine supports a versioned `HalfKP-v1` network as an optional evaluation
backend. Classical evaluation remains the default until a trained network passes
the strength, provenance and integration gates. The intended loop is:

```text
licensed games -> sampled positions -> Stockfish labels -> CUDA training
-> quantized export -> C++ verification -> paired match -> promote or reject
```

No source change is required to train or test another 256-wide network.

An [experimental residual-head implementation](results/2026-10-15-nnue-residual-head.md)
now adds optional V2 training/export and integer inference. It is opt-in via
`--residual-hidden` (0 retains V1). Bounded CPU correctness checks now pass.
[Exact clip-once/SIMD optimisation](results/2026-10-15-nnue-residual-simd.md)
reduced R4/R8 fixed-depth time by about 50%/64% versus the old residual code;
new costs are about 1.09x/1.21x direct in a small shared-host pilot. A nine-second
CPU head-learning diagnostic establishes no meaningful quality advantage.
No production V2 candidate or strength gain is established; promotion remains gated.
`--initialize-from` and `--freeze-transformer` support controlled, matched
head-only pilots. These flags start real training when used with the trainer:
do not invoke full training while the PC is reserved for gaming. The separate
`scripts/nnue/residual_head_pilot.py` deliberately reads only 2,048/512 records
and runs eight CPU-only head updates per arm; even this needs user-authorised
modest CPU use and never runs automatically.

The [NNUE v3 design](../research/designs/2026-10-15-nnue-v3.md) sets the next
goal: stronger equal-time decisions at bounded inference/training cost. It
records the now-complete saved long-confirmation summary, without treating a
summary read as a verified promotion. Its draft plan launches nothing; heavy
work is explicitly deferred while the PC is used for gaming.

The subsequent [matched two-seed head study](results/2026-10-15-nnue-head-study.md)
ran after explicit machine-available permission. Its R4/R8 validation gains
averaged under 1% and paired diagnostic-test intervals included zero. Neither
head was promoted; the conditional strength matches were not launched.

## Verified shared model in the web UI

The existing shared V1 model passed its preserved 800/1,200-game strength
confirmation and all 61 evidence checks. This is distinct from the experimental
residual models. Ordinary UCI/web/native-desktop defaults and release packages
remain unchanged; the desktop GUI is not newly wired for NNUE by this work.

The web server now supports an **explicit** verified profile and startup choice:

```powershell
.venv-nnue/Scripts/python.exe web/server.py `
  --engine build-nnue-native-ipo-screen/Release/chess-engine-uci.exe `
  --verified-nnue networks/verified-shared-v1/model.nnue `
  --default-profile verified-shared-nnue
```

The required network SHA-256 is
`ff25cf447dc6137591ecc2522d23f14e2f9bee0a641dda36ec2cd9c67a762c7c`.
It is checked on explicit registration and again before activation. Missing,
wrong-hash or unknown-default requests fail clearly; no experimental network
is silently substituted. The engine must also confirm loading through UCI.
NNUE weight is explicitly 100%. Classical remains selectable and remains the
startup default if `--default-profile` is omitted. The verified badge identifies
the model, not a new strength confirmation of every development executable.

On this workspace the approved network was copied, without changing the source,
from `E:/Dev/Forklift-Research/models/nnue-v2-factorization-20260912/shared/model.nnue`
to the local, Git-ignored `networks/verified-shared-v1/model.nnue`, and its hash
was rechecked. It is **not distributed by this Git commit or a new release**.
A different checkout needs the exact approved artifact and cannot use an
arbitrary network with this verified profile. Existing `--nnue` remains available
for clearly separate experimental profiles.

Convenience launcher on this PC:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_verified_nnue_web.ps1 -Native
```

Without `-Native` it uses the local portable `build-singular` executable.
`-NetworkPath` supplies the approved artifact elsewhere; `-NoOpen` leaves the
browser closed. `-CheckOnly` validates files and prints the selected command
without starting a server. The launcher checks the hash, never downloads weights, and
requires the requested engine build to exist. It does not publish a release
or apply a global promotion registry change.

### Local build profile

The Ryzen 9 5900X Windows screen measured approximately 7.25% less paired
fixed-depth time for combined native+IPO versus portable, with identical trees.
All 14 CTests pass for that configuration. It is a three-pair, best-of-three
exploratory build screen, not an independently confirmed speed or Elo result;
the handwritten output kernel is still SSE2. The AVX2 build is non-portable.

```powershell
cmake -S . -B build-nnue-native-ipo-screen -DCHESS_BUILD_GUI=OFF `
  -DBUILD_TESTING=ON -DCHESS_NATIVE_ARCH=ON -DCHESS_ENABLE_IPO=ON
cmake --build build-nnue-native-ipo-screen --config Release --parallel 6
ctest --test-dir build-nnue-native-ipo-screen -C Release --output-on-failure
```

See [raw paired build evidence](../research/experiments/2026-10-15-nnue-native-ipo-cost.json).
CPU-specific builds must not replace portable release binaries for other hosts.

The October 13 inference optimization fuses ordinary-move accumulator copies
and feature deltas without changing the model format or scores. Full-rebuild
parity, cross-platform validation, and preliminary repeated timing are in
[the fused-update report](results/2026-10-13-nnue-fused-updates.md). These
throughput measurements are separate from model-strength promotion evidence.

## Hardware and environment

A Ryzen 9 5900X, RTX 3070 8 GB, and 32 GB RAM are sufficient for this model.
Teacher labelling is CPU-bound; training fits comfortably on the GPU. Several
small Stockfish processes normally produce labels faster than one process using
every hardware thread.

Create an isolated environment from the repository root:

```powershell
py -3 -m venv .venv-nnue
.\.venv-nnue\Scripts\python.exe -m pip install -r scripts\nnue\requirements.txt
```

Install the CUDA-enabled PyTorch wheel selected for the installed NVIDIA driver
if the requirements install did not provide one. Verify CUDA before a long run:

```powershell
.\.venv-nnue\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The Windows pipeline has been exercised with Python 3.13, CUDA PyTorch, and an
RTX 3070. The exact PyTorch wheel is deliberately not pinned because supported
driver/runtime combinations change.

## Data contract and preflight checks

The compact format stores a packed board, Stockfish centipawn label from the
side-to-move viewpoint, game result from the same viewpoint, side to move,
source-game id, and ply. The test suites protect the feature encoding, score and
result perspective, deterministic whole-game split, compact binary format,
quantization, and Python/C++ prediction agreement.

The trainer rejects repeated resolved input paths within a split and any path
shared by training and validation before creating outputs or setting up training.
This is a cheap guard, **not** proof of game/content independence: copied files,
hard links, duplicate games and equivalent feature inputs still require an
audit. Supplied validation files are now labelled `provided-validation-shards`
with explicit unverified game/effective-input status in new training manifests;
old artifacts are not rewritten. The existing generator/merger's whole-game
assignment and cross-split deduplication remain separate protections.

When the machine is free, the path-only checks can run without Torch:

```powershell
python tests/nnue_dataset_paths_tests.py
```

The full preflight checks remain:

```powershell
.\.venv-nnue\Scripts\python.exe tests\nnue_dataset_tests.py
.\.venv-nnue\Scripts\python.exe tests\nnue_training_tests.py
ctest --test-dir build-pc -C Release --output-on-failure
```

Run these before committing CPU-days to labelling.

## Generate a five-million-position baseline

The official [Lichess open database](https://database.lichess.org/) publishes
standard-game archives under CC0 with SHA-256 checksum files. Record and verify
the published archive checksum before generation. A modern monthly archive is a
large sampling reservoir; the generator stops after the requested target and
does not try to label every game or position.

This is the recommended Ryzen 9 5900X production command. Adjust only the three
paths if the July 2026 archive and Stockfish are stored elsewhere:

```powershell
$Corpus = "D:\ChessData\lichess_db_standard_rated_2026-07.pgn.zst"
$Stockfish = "$PWD\.tools\user-engines\external-stockfish-18\stockfish-windows-x86-64.exe"
$Dataset = "D:\ChessData\halfkp-5m-sf18-20k"

.\.venv-nnue\Scripts\python.exe scripts\nnue\generate_shards.py `
  --engine $Stockfish `
  --pgn $Corpus `
  --output-dir $Dataset `
  --shards 16 --jobs 6 --threads 2 --hash 256 `
  --source-name "Lichess standard rated 2026-07" `
  --source-license "CC0" `
  --source-url "https://database.lichess.org/standard/lichess_db_standard_rated_2026-07.pgn.zst" `
  --nodes 20000 --sample-rate 0.04 `
  --min-ply 8 --max-ply 180 `
  --validation-fraction 0.1 --seed 1 `
  --target-training-positions 5000000 --target-oversample 1.15
```

Six two-thread teachers use at most 12 engine threads and 1.5 GiB of Stockfish
hash, leaving capacity for decompression and the operating system. The low
sample rate spreads labels across many games. Sixteen deterministic shards make
interruption recovery and later provenance inspection manageable.

The coordinator prints positions, label rate, elapsed time, and ETA. Repeating
the exact command resumes: complete shard manifests and output checksums are
validated before a worker is skipped. It globally deduplicates training data,
then validation data against training, and deterministically caps `train.nnuebin`
at exactly five million records when sufficient source positions were sampled.
Increase `--target-oversample` if the final warning reports a shortfall.

Important outputs are:

```text
halfkp-5m-sf18-20k/
  train.nnuebin
  validation.nnuebin
  dataset.manifest.json
  parts/                         resumable source shards and manifests
```

Keep the manifest with the binaries. It records source and teacher checksums,
sampling/split parameters, generator identity, merge counts, and output hashes.

## Compare teacher budgets

Do not double the cost of the full five-million run merely to measure label
stability. Use a representative 100,000-position diagnostic first:

```powershell
.\.venv-nnue\Scripts\python.exe scripts\nnue\generate_shards.py `
  --engine $Stockfish --pgn $Corpus `
  --output-dir "D:\ChessData\teacher-quality-100k" `
  --shards 8 --jobs 6 --threads 2 --hash 128 `
  --source-name "Lichess standard rated 2026-07 teacher comparison" `
  --source-license "CC0" `
  --source-url "https://database.lichess.org/standard/lichess_db_standard_rated_2026-07.pgn.zst" `
  --nodes 5000 --comparison-nodes 20000 `
  --sample-rate 0.02 --validation-fraction 0.1 --seed 1 `
  --target-training-positions 100000 --target-oversample 1.15
```

The same sampled boards receive both labels. Stockfish's hash is cleared before
each budget so the 20k search cannot reuse work from the preceding 5k search.
The dataset manifest aggregates mean difference, MAE, RMSE, maximum absolute
difference, and score-sign agreement. Use this evidence to decide whether 20k
labels justify their cost.

The completed 2026-08-20 diagnostic compared 127,784 identical positions.
The 20k labels differed by 366.40 cp MAE and 3,260.28 cp RMSE, with 97.499%
score-sign agreement (3,196 disagreements). The deeper budget is selected for
the first 5M baseline: its fourfold node cost projects to about 21 hours on the
measured eight-worker Ryzen 9 5900X host, while the sign changes are too common
to treat the 5k labels as equivalent. See
`docs/results/2026-08-20-stockfish-teacher-budget.md` for provenance, caveats,
checksums, and the exact command.

## Audit data coverage

Run the streaming audit before training:

```powershell
.\.venv-nnue\Scripts\python.exe scripts\nnue\dataset_diagnostics.py `
  --data "$Dataset\train.nnuebin" `
  --output "$Dataset\training-diagnostics.json"
```

It checksums the input and reports HalfKP feature coverage/frequency, king-square
coverage, phase, material imbalance, teacher magnitude/sign, game result, and
ply distributions. Sparse king squares or many features seen only a handful of
times are a reason to improve sampling/data before tuning the model.

The historical 5M audit saw 37,890/40,960 allocated inputs (92.50%):
3,070 were unseen and 21,184 occurred at most 100 times, including zero.
Among seen inputs the median frequency was 114, and 18,114 occurred at most
100 times. The raw-slot figures are retained for reproducibility, but are not
a sound measure of missing legal-chess features.

Correction (2026-10-16): 2,656 allocated slots are structurally impossible:
a non-king piece cannot occupy the anchor king square, and pawns cannot be
on the first/eighth ranks. Their union is 640 + 2,048 - 32 = 2,656 slots.
The remaining denominator is 38,304. An independent full-5M packed-board
[audit](../research/experiments/2026-10-16-feature-coverage-audit.json) confirmed
zero excluded activations and reproduced all 13 historical raw metrics:
37,890 seen slots correspond to 98.919% coverage and only 414 unseen
structurally possible slots, not 3,070 actionable gaps.
These necessary occupancy rules do not certify reachability or balanced
training coverage. New audits report both denominators, excluded activations
and seen-only low-frequency counts; historical evidence is not rewritten.
Long-tail imbalance remains a hypothesis to measure, not a demonstrated reason
to prefer one sampling policy or repeat training.

## Combine data produced on Windows and Debian

The portable merger accepts either worker part manifests or complete dataset
manifests copied beside their `.nnuebin` files. This permits platform-specific
Stockfish executables: their hashes are all preserved, while teacher node
budgets, optional comparison budgets, UCI identities when present, and the
game-split seed/fraction must agree.

The simplest safe workflow is to give each machine different monthly archives,
use the same `--seed` and `--validation-fraction`, complete a coordinator run on
each, then copy both output directories to the main machine. Merge them with:

```powershell
$Manifests = @(
  "D:\ChessData\windows-shards\dataset.manifest.json",
  "D:\ChessData\debian-shards\dataset.manifest.json"
)

.\.venv-nnue\Scripts\python.exe scripts\nnue\merge_datasets.py `
  --manifest $Manifests `
  --output-dir "D:\ChessData\halfkp-combined" `
  --target-training-positions 5000000
```

For worker-level transfers, copy each `part-NNNN.manifest.json` with its
`part-NNNN.train.nnuebin` and `part-NNNN.validation.nnuebin`, then pass all part
manifest paths to the same command. Recorded absolute Windows/Linux paths may
differ: the merger locates files beside the copied manifest, verifies their
SHA-256 values, globally deduplicates, prevents train/validation position
leakage, and emits a new recursively mergeable provenance manifest.

Do not bypass a rejected contract. Different teacher budgets or split seeds
should become separate experiments rather than one silently mixed dataset.

## CUDA training and export

Keep the existing 256-wide architecture for the larger-data baseline so its
result measures data scale and quality independently. This command trains with
game-disjoint validation, checkpointing, early stopping, quantitative metrics,
quantization validation, and mandatory C++ export verification:

```powershell
$Dataset = "D:\ChessData\halfkp-5m-sf18-20k"
$Network = "D:\ChessNetworks\halfkp-256-5m-sf18-20k.nnue"

.\.venv-nnue\Scripts\python.exe scripts\nnue\train.py `
  --data "$Dataset\train.nnuebin" `
  --validation-data "$Dataset\validation.nnuebin" `
  --output $Network `
  --hidden 256 --batch-size 2048 --epochs 32 --workers 4 `
  --device cuda --learning-rate 0.001 --minimum-learning-rate 0.00001 `
  --scheduler cosine --early-stopping-patience 5 `
  --result-weight 0.15 --target-scale 600 --huber-beta-cp 100 `
  --hidden-scale 1024 --output-scale 64 --verify-samples 512 `
  --cpp-tools .\build-pc\Release\chess-engine-tools.exe
```

The trainer reports validation RMSE, MAE, score-sign accuracy, throughput, and
GPU peak memory each epoch. The final manifest also slices bias, MAE, RMSE, and
sign accuracy by side-to-move king square, phase, material imbalance, and
teacher-evaluation magnitude. It writes last/best/periodic v2 checkpoints, JSON
and CSV metrics, model weights, the deployable quantized network, and a
checksummed training manifest. Export fails instead of clipping overflowing
integer weights or accepting a Python/C++ prediction mismatch.

The historical baseline uses `--loss centipawn-huber`. Experiments can instead
use `--loss wdl --wdl-scale 400` to optimize calibrated win probability. The
teacher centipawn score is converted through a stable logistic function, the
game result is blended in probability space using `--result-weight`, and the
best checkpoint is selected by game-disjoint validation loss. The model still
exports centipawn values in the unchanged `HalfKP-v1` network format, so WDL
training does not require a different C++ loader. Manifests record the loss,
calibration scale, validation Brier score, centipawn errors, and selection
objective.

Resume an interrupted run with the original options plus:

```powershell
--resume "D:\ChessNetworks\halfkp-256-5m-sf18-20k.checkpoint.pt"
```

The original epoch count must remain unchanged when resuming the cosine
scheduler.

## Test and promote the resulting network

Inspect a known position through both evaluators and benchmark the network:

```powershell
.\build-pc\Release\chess-engine-tools.exe --eval --fen "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2P5/2NP1NP1/PP2PPBP/R1BQ1RK1 b - - 0 9"
.\build-pc\Release\chess-engine-tools.exe --eval --fen "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2P5/2NP1NP1/PP2PPBP/R1BQ1RK1 b - - 0 9" --nnue $Network
.\build-pc\Release\chess-engine-tools.exe --bench --bench-depth 8 --bench-tt 256 --threads 1 --nnue $Network
```

Then compare the candidate against classical evaluation using the identical
engine revision on both sides:

```powershell
py -3 scripts\compare_engines.py `
  --baseline HEAD --candidate HEAD `
  --candidate-eval-file $Network `
  --games 400 --tc 10+0.1 --threads 1 --hash 256 --concurrency 4
```

If the diagnostic is competitive, run the larger SPRT described in
`docs/BENCHMARKING.md`. Promote only a network that passes correctness/export
gates and statistically beats the current champion. Until then, leave classical
evaluation as the default and keep rejected experiments documented.

For the shared-feature candidate, `run_strength_screen.py --overnight` freezes a
two-stage confirmation contract: 800 games at `30+0.3`, followed by 1,200 games
at `90+0.9`, with distinct fixed seeds. Adjudicate its preserved evidence with:

```powershell
.\.venv-nnue\Scripts\python.exe scripts\nnue\verify_promotion.py `
  --series-dir "D:\ChessMatches\shared-nnue-confirmation" `
  --expected-network-sha256 <approved-64-character-sha256> `
  --output "D:\ChessMatches\shared-nnue-confirmation\promotion-verification.json"
```

The verifier returns exit code 0 only when both stages contain every
predeclared game, use the same checksummed executable and checksummed network,
match the frozen time controls/options/seeds, have zero technical terminations,
and report an Elo interval whose lower bound is above zero. Exit code 2 means a
clean series has a live coordinator; exit code 1 means the evidence fails closed.
New runs preserve a five-second coordinator heartbeat; a dead process or a
heartbeat older than 60 seconds is reported as interrupted, even if archived
`series.json` still says `running`. Historical runs use their match-runner PID.
It also requires the embedded series results to match the separately preserved
`result.json` artifacts and rechecks exact Python/C++ export verification. The
verifier also starts one short-lived copy of the frozen executable and requires
an explicit UCI load-success response for the approved network, with no load or
activation error. This probe changes only that temporary process; the verifier
never changes a release by itself.

To replace an abruptly interrupted long stage while retaining its already
completed 800-game short stage, use `run_strength_screen.py --recover-long-from
<original-series-directory>` with the same frozen executable and training
experiment, and a new empty `--run-dir`. This selects the separately versioned
October 12 recovery contract (1,200 games at `90+0.9`, seed `202610120`). It
references and checksums the reused result, excludes the partial long sample,
and refuses to replace any existing terminal long-stage result. See the
[recovery record](results/2026-10-12-nnue-interruption-recovery.md).

After an explicit user pause of that recovery, add `--exclude-paused-series
<paused-recovery-directory>` to the command and use a new empty run directory.
This selects the separately committed restart contract (1,200 games at
`90+0.9`, seed `202610121`) and preserves checksum references to the excluded
paused sample. It never appends partial games or discards a terminal result.

The local web UI applies the same explicit activation check whenever an NNUE
profile is first selected. A missing, corrupt, or silently rejected network is
shown as a disconnected profile instead of playing games under the classical
fallback while labelled as NNUE.

UCI activation is independent of source code:

```text
setoption name EvalFile value D:\ChessNetworks\halfkp-256-5m-sf18-20k.nnue
setoption name Use NNUE value true
setoption name NNUE Weight value 100
```

`NNUE Weight` accepts `0..100`. `100` is pure NNUE and preserves the original
behavior; intermediate values blend the classical and neural centipawn scores.
Changing the weight clears search state through the UCI option path. Treat
hybrid weights as measured experiments: they evaluate both backends and may
trade throughput for complementary positional information.

## Later experiments

The first NNUE v2 experiment adds optional shared piece-square features during
training (`--feature-factorization`). A shared 640-row embedding is summed with
the existing king-conditioned embedding. At export it is folded into the existing
40,960 rows, preserving the HalfKP-v1 file format and C++ inference cost. This is
an application of established feature factorization, not a novel-method claim.
See [the experiment contract](results/2026-09-12-nnue-feature-sharing.md).

`scripts/nnue/run_factorization_experiment.py` runs the shared model followed by a
matched original-feature control. Both use the same data, seed and training
settings; it verifies dataset hashes and requires exact Python/C++ export checks.
The live dashboard accepts `--training-run-dir` to show epoch progress, GPU memory
and training/validation learning curves. Checkpoints are saved every epoch.


The five-million 256-wide baseline scored 32.5% over 400 games and was rejected.
Follow-up probability-space WDL training and classical/NNUE blending improved
small screens but did not establish a gain. Full results are in
`docs/results/2026-08-21-five-million-nnue.md`.

Change one variable at a time. First target the measured long-tail features and
prototype a stronger two-perspective hidden stack or HalfKA-style representation;
then consider scaling toward 20M positions if the learning curves justify it.
The trainer already exposes hidden width, target/result blending, loss mode and
scale, learning-rate scheduling, quantization scales, and reproducible seeds.
Phase-aware sampling and self-play remain candidate inputs, not assumed wins.
Every format or feature change must be versioned and retain exact Python/C++
agreement tests.
