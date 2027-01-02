# Editing conventions

## Naming
Follow nearby code. Native types use PascalCase, functions and fields
use lower camel case, and member storage sometimes has a trailing underscore.
Python modules and functions use snake case. Dated experiment records
start with `YYYY-MM-DD-` and have descriptive suffixes.

## Formatting and linting
Keep existing indentation and local brace style. The root has no common
formatter configuration. CMake exposes strict warnings. CI runs
`node --check web/app.js`. Check staged whitespace with `git diff --cached --check`.

## Imports and module boundaries
Use `chess_core.hpp` when a native client needs the aggregate engine API.
Scripts resolve repository paths from `__file__`. Python tests commonly
import a specific script by path or insert the scripts directory locally.

## Errors and logging
Send protocol responses on the UCI stream. Use `info string` for diagnostics.
Handle invalid moves and rejected weights explicitly. Match tooling keeps
process output, configuration and technical failures separate from scores.

## Test conventions
Keep focused native invariants in `tests/` and Python checks in
`*_tests.py`. Use small deterministic fixtures and new output locations.
Document changes to experiment contracts separately from collected data.

## Evidence
- [C++ API](../../src/chess_core.hpp), [UCI handling](../../src/uci.cpp) and [network loader](../../src/nnue.hpp)
- [Worker tests](../../tests/worker_screen_tests.py), [match runner](../../scripts/compare_engines.py) and [CI](../../.github/workflows/ci.yml)
