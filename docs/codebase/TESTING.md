# Test matrix

## Test stack and commands
Follow [portable setup](../DEVELOPMENT.md#portable-headless-setup) for
CMake, CTest and the activated Python environment. Start at the root.
These commands run tests without downloading engines or starting a match.

```sh
python tests/worker_screen_tests.py
python tests/worker_study_tests.py
python tests/worker_controls_tests.py
python tests/helper_schedule_tests.py
python tests/paired_calibration_tests.py
python tests/benchmark_threads_tests.py
python tests/compare_engines_tests.py
python tests/champion_gate_tests.py
python tests/calibrate_rating_tests.py
python tests/calibration_dashboard_tests.py
python tests/nnue_promotion_tests.py
python tests/nnue_series_lifecycle_tests.py
python tests/nnue_dataset_paths_tests.py
python tests/rift_sampling_tests.py
python tests/web_nnue_profile_tests.py
python scripts/generate_research_figures.py --check
```

## Layout
Native CTest entries are registered in CMake. Python files use unittest
or explicit integration checks. The web smoke test and worker lifecycle
test need python-chess. Full training tests may import PyTorch.

## Scope matrix

| Where | What to run |
|---|---|
| Cloud or PC, focused | [Two-target build](../../AGENTS.md#quick-check-from-the-repository-root) and relevant Python tests above |
| Cloud or PC, full portable | Build all default headless targets, then `ctest --test-dir build-cloud -C Release --output-on-failure`. The tests named benchmark here check depth-one options. |
| Local or suitable isolated runner | UCI lifecycle on four available logical CPUs, real web smoke on loopback, small perft fixtures. Commands below use single-configuration paths. |
| Windows PC | Clock regression, model reload, native AVX2 and process timing. Use `build-cloud/Release/chess-engine-uci.exe` for a Visual Studio portable build. |
| Dedicated measurement host | [Fixed-depth and timed worker protocol](../BENCHMARKING.md#independent-worker-study), matched games, rating ladders or promotion runs with recorded hardware |
| Training host | [Teacher and NNUE procedures](../NNUE.md). Budget CPU labelling and GPU training separately. |

```sh
./build-cloud/chess-engine-tools --perft-tests --max-depth 3
python tests/worker_uci_stress.py ./build-cloud/chess-engine-uci
node --check web/app.js
python tests/web_api_smoke.py --engine ./build-cloud/chess-engine-uci
python tests/web_api_smoke.py --engine ./build-cloud/chess-engine-uci --independent-workers
```

```powershell
$uci = 'build-cloud/Release/chess-engine-uci.exe'
& build-cloud/Release/chess-engine-tools.exe --perft-tests --max-depth 3
python tests/worker_uci_stress.py $uci
python tests/uci_clock_regression.py $uci
python tests/uci_clock_regression.py $uci --independent-workers
python tests/uci_terminal_tests.py $uci --threads 2
node --check web/app.js
python tests/web_api_smoke.py --engine $uci
python tests/web_api_smoke.py --engine $uci --independent-workers
```

## Isolation
Worker analysis tests use synthetic rows. They never invoke the Windows
timers or a reference engine. The live lifecycle test launches the supplied
engine and checks legal PVs, cancellation, changing settings, restricted
moves and shutdown. The web smoke test uses a temporary engine library, a
local archive and a loopback port. Run it only where these are available.

## Quality signals
At handoff `7de8e17`, Windows portable Release passed 16 CTests, the
depth-three perft suite, 54 clock samples, JavaScript syntax and web
smoke checks. The original 12 Python suites passed all 168 tests and the
figure check passed on both Python 3.13.14 and 3.14.0 with chess 1.11.2.
The lifecycle test passed with classical evaluation and with the local
R8 network. These checks establish behaviour on that build. Benchmark
results, wider platform coverage and promotion decisions remain separate.
The CI workflow has no minimum line-coverage threshold.

## Evidence
- [CTest declarations](../../CMakeLists.txt), [CI](../../.github/workflows/ci.yml) and [clock test](../../tests/uci_clock_regression.py)
- [Synthetic analysis](../../tests/worker_screen_tests.py), [live workers](../../tests/worker_uci_stress.py) and [web smoke](../../tests/web_api_smoke.py)
