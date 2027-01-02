# Research Data Policy

## Storage tiers

### Git: compact and reviewable

Store experiment definitions, small CSV registries, plotting code, final SVGs,
checksums and written decisions in the repository. Every row must identify a
source document or external experiment directory.

### `E:\Dev\Forklift-Research`: large and durable

Store source archives, generated positions, labels, networks, checkpoints,
PGNs, raw logs and packaged experiment snapshots outside Git. Treat raw inputs
as immutable. Derived data must record the inputs and script version that
created it.

### Scratch space: disposable

Build trees, caches and incomplete downloads may remain in the existing ignored
repository directories. They are not evidence until registered and checksummed.

## Minimum experiment record

Every result intended for research use should preserve:

- experiment ID, hypothesis and predeclared primary metric;
- UTC start/end time and completion state;
- Git commit, dirty-state flag and executable/model hashes;
- CPU, GPU, memory, operating system, compiler and relevant power settings;
- dataset, opening-suite and teacher provenance plus checksums;
- seeds, time control, threads, hash, concurrency and adjudication;
- raw result, uncertainty, failures and the retain/reject decision; and
- whether the result was exploratory, confirmatory or anecdotal.

## Transfer between machines

1. Create a fresh run ID in a durable location outside the checkout. The
   Windows archive path above is one example. Use an equivalent persistent
   volume elsewhere. Keep raw files immutable and separate partial attempts.
2. Record the exact command, working directory, Git SHA and status, tool
   versions, options, start/end times and host load alongside the artifacts.
   Keep a manifest of relative file names and SHA-256 values. For individual
   files use `Get-FileHash -Algorithm SHA256 -LiteralPath PATH` on Windows,
   `sha256sum PATH` on Linux or `shasum -a 256 PATH` on macOS.
3. Transfer permitted files with the manifest. Compare hashes on the
   receiving host **before** replay. Keep the original manifest, including
   original paths. Map new local paths separately. A missing file blocks
   the corresponding reproduction. Never substitute a similarly named model.
4. Link the external run ID and checksums from a compact record under
   `research/experiments/` and report the decision in `docs/results/`.
   Remove local account paths and credentials from public summaries.
   Keep model files, PGNs, logs, checkpoints, datasets and binaries external.
   Check `git diff --cached --stat` and inspect the actual staged files.
   Git worktrees and cloud clones do not carry ignored files across hosts.

## Rules against accidental bad science

- Do not tune on a permanent holdout set.
- Do not report the screening match used to select a candidate as independent
  confirmation.
- Do not silently discard failed runs or inconvenient seeds.
- Do not compare runs whose compute budgets differ without saying so.
- Do not convert Chess.com accuracy or a single-game review into engine Elo.
- Do not claim a method is novel until relevant literature has been searched.
