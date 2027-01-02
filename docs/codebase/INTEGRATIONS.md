# External interfaces

## Integration inventory
| Boundary | Traffic and setup |
|---|---|
| Web board | Browser to local Python HTTP server at `127.0.0.1:8765` by default, then UCI over subprocess pipes |
| Engine profiles | User-supplied executables or an optional Stockfish release download with a configured digest |
| Match runner | Cute Chess CLI launches UCI binaries and reads an EPD book. Setup may download missing tools or openings. |
| Training | Local game archives, teacher processes, labelled shards, PyTorch checkpoints and exported networks |
| Distribution | GitHub Actions builds and packages the project. Publishing is separate from a development branch push. |

## Data stores
The web library defaults to `.tools/user-engines/engines.json`.
`CHESS_USER_ENGINE_ROOT` changes its root. Experiments exchange files and
manifests. The local setup requires no database, queue service or API gateway.

## Credentials and trust
Headless tests need no service account. Keep Git authentication in the host
credential manager. Keep the HTTP bridge on loopback and use trusted UCI
executables. A profile can launch a real program on that machine.

## Failure behaviour
The verified profile checks the pinned model and probes activation. The
match runner records termination reasons. Treat a technical failure as a
separate decision even if the score is favourable.

## Observability
Use UCI telemetry, the match directory and the calibration dashboard.
Confirm its run directory and timestamps before interpreting an old error.
For storage and transport see the [data policy](../../research/DATA_POLICY.md).

## Evidence
- [Web profiles and routes](../../web/server.py), [match runner](../../scripts/compare_engines.py) and [dashboard](../../scripts/calibration_dashboard.py)
- [NNUE verification](../../scripts/nnue/verify_promotion.py) and [release workflow](../../.github/workflows/release.yml)
