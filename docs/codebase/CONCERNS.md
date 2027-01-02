# Risks and cleanup decisions

## Highest priorities
1. The [completed pilot](../results/2027-01-02-independent-workers.md) has 20
   opening pairs. [Aspiration controls](../results/2027-01-02-independent-workers.md#aspiration-and-clock-controls)
   isolate a timing effect. The pilot still measures a bundle.
2. At depth one a forced quiet stalemate in the [Qc7 fixture](../results/2027-01-01-stockfish-18-audit.md#3-a-shared-blind-spot-at-the-search-horizon)
   received a winning score. Preserve the mate and escape controls when fixing it.
3. Previous candidates cleared a strength boundary and still failed a
   technical gate. Treat crashes, timeouts and disconnects as first-class results.

## Technical debt and cleanup
The source audit at `d785abf` found 282 distinct Git blobs across 282 files.
The practical duplication was in roadmap lists and setup instructions.
Their entry points now link to the current roadmap and development guide.
The redundant `build-win64/` rule was covered by `build-*/`. Additions to
the NNUE environment stay ignored.

Keep both piece sets. The desktop reads PNG and the web UI reads SVG.
Keep reference kernels, test fixtures, platform scripts and historical
reports. The v1 roadmap describes a different milestone. The source and
published Wiki have separate histories.

## Local boundaries
The development server can launch user-selected binaries. Keep it local
and verify external artifacts before use. Fresh clones lack ignored
models, external engines and raw data. Machine-local work on board vision
and earlier search or data scripts was deliberately left in its original
checkout. Compare each pending diff with main before porting. Do not copy
an older search header over the worker implementation.

## Scaling
The original root split serialized the first move. Independent workers can
duplicate work and contend for the same table. Measure paired elapsed time,
clock overruns and move quality as well as processor utilisation.

## High-churn files
At the January 1 base, the preceding 90 days touched `docs/DEVELOPMENT.md`
17 times, `docs/NNUE.md` 12, `src/search.hpp` and `CMakeLists.txt` 10 each,
and `src/nnue.hpp` eight. Search and web handling both exceed 500 lines.
Prefer narrowly scoped changes with regression tests. The production scan
found no TODO, FIXME or HACK markers. The issues above have independent evidence.

## Decisions
The [active roadmap](../ULTIMATE_ROADMAP.md#next-steps-in-order) sets priorities.
No unresolved setup decision blocks cloud work. A future change in default
behaviour requires its own evidence and review.

## Evidence
- [Worker interruption](../../research/experiments/2027-01-01-workers-interruption.json), [technical gate](../results/2026-09-11-clock-management.md) and [search](../../src/search.hpp)
- [Desktop assets](../../src/main.cpp), [web assets](../../web/app.js) and [ignore rules](../../.gitignore)
- Inspect `git ls-tree -r d785abf` and `git log --since=2026-10-03 --name-only --format= d785abf` for the original inventory and change history.
