# Build and runtime requirements

## Runtime summary
Portable UCI and tools targets use C++17 and platform threads. The
headless build can play classical chess without files from the NNUE archive.

## Production dependencies
| Component | Needs |
|---|---|
| Desktop | SFML 2.6 graphics, window, system and audio. Windows packages include runtime DLLs. |
| Web | Python HTTP server, `python-chess==1.999`, a UCI executable and browser JavaScript |
| Neural inference | A compatible quantized network supplied explicitly to C++. No training framework is loaded by the engine. |

## Development toolchain
Use Git, CMake 3.21+, a C++17 compiler, CTest and a platform shell.
Web CI uses Python 3.13, pip and Node for JavaScript syntax checking.
Training adds NumPy, python-chess, PyTorch and zstandard. CUDA setup
belongs on the training host. The repository has no container build.

## Key commands
Use [portable setup](../DEVELOPMENT.md#portable-headless-setup) and the
[test matrix](TESTING.md). The [NNUE guide](../NNUE.md#hardware-and-environment)
covers the separate training environment.

## Environment and configuration
CMake enables the GUI by default. Disable it explicitly for headless builds.
`CHESS_NATIVE_ARCH` and `CHESS_ENABLE_IPO` default off. An AVX2 binary
built with native MSVC options should stay on compatible hardware.

## Evidence
- [Targets, flags and libraries](../../CMakeLists.txt)
- [Web dependencies](../../web/requirements.txt), [training dependencies](../../scripts/nnue/requirements.txt) and [CI](../../.github/workflows/ci.yml)
