# Contributing to `msspec-gpu-solvers`

Contributions that improve numerical accuracy, solver performance, hardware portability, test coverage, or documentation are welcome.

## Development Workflow

1. Fork the repository and create a topic branch from `main`.
2. Keep changes focused and preserve physical/numerical consistency across existing baselines.
3. Verify your changes before opening a pull request:
   ```bash
   python3 examples/benchmark_compare.py --help
   ```
4. Document any new options or numerical methods in `docs/` alongside `README.md`.

## Reporting Issues

Please use the repository issue templates and include your compiler/Python/CUDA toolchain versions and a minimal reproducible input.
