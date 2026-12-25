# Contributing

Thanks for your interest in MxHarmonia.

- **License:** by submitting a pull request you agree that your contribution is licensed under Apache-2.0 (inbound = outbound). Please sign off your commits (`git commit -s`, Developer Certificate of Origin).
- **Tests:** run `pytest -q` before opening a PR. If you change the C++ kernel, rebuild it with `scripts/build_harmonia_core.sh` (Linux/macOS) or `scripts/build_harmonia_core.bat` (Windows) and run the full suite with the native library present.
- **Scope:** this repository is the standalone integration engine. Platform adapters, workflow orchestration and GUI belong to downstream projects.
- **Benchmarks:** any new accuracy/speed claim must include dataset description, seeds, and exact hardware/thread settings; please keep deterministic checks (same seed, thread invariance) green.
