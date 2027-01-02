# Working on Forklift

Read the [active roadmap](docs/ULTIMATE_ROADMAP.md#current-handoff) first.
It owns priorities, evidence and the next decision. Use the
[setup guide](docs/DEVELOPMENT.md#development-environment-verification) and
[repository map](docs/codebase/STRUCTURE.md) for commands and file locations.

- Inspect `git status -sb`, `git worktree list` and `git log -5 --oneline`.
  Check the requested branch and base before editing. Preserve dirty and
  untracked files, local models and ongoing runs. Use a separate branch and
  build directory for unrelated work. Never reset or clean a shared checkout.
- Keep the [champion registry](research/champion.json) and historical records
  intact. Ordinary UCI starts with classical evaluation and one thread.
  Independent Workers, NNUE, ProbCut and singular extensions require explicit
  selection. A speedup, a fitted rating or a pilot cannot promote a default.
- Cloud work can cover C++17 headless builds, unit tests, small fixtures,
  analysis of committed results and documentation. Keep heavy runs on a
  suitable, available host with an agreed budget. Replay the completed
  worker pilot with `python scripts/worker_study.py`. Do not launch
  measurements, matches, teacher searches or training as a setup check.

## Quick check from the repository root

```sh
cmake -S . -B build-cloud -DCHESS_BUILD_GUI=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cloud --config Release --parallel 2 --target chess-core-tests chess-engine-uci
ctest --test-dir build-cloud -C Release -R '^(chess-core-tests|uci-smoke)$' --output-on-failure
```

Run [targeted checks](docs/codebase/TESTING.md) for the changed area. For
search work cover legal moves, board restoration, stop/restart, TT bounds,
clock behaviour and single-thread parity. Record exactly which checks ran.

Follow the [data policy](research/DATA_POLICY.md). Freeze the plan before
collecting results. Keep large artifacts outside Git. Commit small logical
changes, inspect the staged diff and push to the requested branch. Hand off
the SHA, test results, unfinished work and next command. Never rewrite
published history to remove a failed experiment.
