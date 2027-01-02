# Forklift repository map

Start with the [decision queue](../ULTIMATE_ROADMAP.md#next-steps-in-order)
and [setup guide](../DEVELOPMENT.md#development-environment-verification).
For a particular task, see [stack](STACK.md), [runtime flow](ARCHITECTURE.md),
[conventions](CONVENTIONS.md), [integrations](INTEGRATIONS.md),
[tests](TESTING.md) or [risks and cleanup](CONCERNS.md).

## Top-level map

| Path | What belongs there |
|---|---|
| `src/` | C++ board, search, evaluation, time management, UCI and desktop code |
| `tests/` | Native fixtures, Python unit and integration checks, diagnostic programs and the small EPD suite |
| `scripts/` | Platform builds, web launchers, UCI checks, matches, calibration, worker analysis and promotion |
| `scripts/nnue/` | Collection, split validation, training, export checks and experiment orchestration |
| `web/` | HTTP bridge, board interface, dashboard page, styles and requirements |
| `assets/` | Web SVG pieces, desktop PNG pieces and app icon source |
| `resources/windows/` and `macos/` | Native icon resources and bundle metadata |
| `docs/` | Active roadmap, procedures, architecture notes, assets, release notes and dated reports |
| `research/` | Champion registry, experiment contracts and summaries, designs and CSV evidence |
| `wiki/` | Versioned source for the separately published technical manual |
| `.github/workflows/` | CI and release automation |

## Entry points
CMake builds `src/uci_main.cpp` for UCI, `src/tools_main.cpp` for diagnostics
and `src/main.cpp` for the desktop. `web/server.py` launches the bridge.
`Play-Forklift.cmd` and `Play-Forklift-R8.cmd` require local model files.

## Module boundaries
The UCI library and desktop call the shared engine directly. Python
experiments drive binaries over UCI. Keep offline model training separate
from C++ inference. Put the active queue only in the roadmap.

## Naming and organization
Use a fresh `build-*` directory per toolchain. Git ignores `.tools/`,
`.venv/`, `.venv-web/`, `.venv-nnue/`, `artifacts/`, `networks/` and
local `data/`. Preserve the tracked CSVs under `research/data/`.

## Evidence
- [Build declarations](../../CMakeLists.txt), [web server](../../web/server.py) and [Windows launcher](../../Play-Forklift.cmd)
- [Ignore rules](../../.gitignore) and [data policy](../../research/DATA_POLICY.md)
