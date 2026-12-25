# Changelog

## 0.1.0 — 2026-12-26

First formal public release (Apache-2.0). Consolidates the pre-release development builds; single-covariate results are bitwise reproducible for a fixed seed and independent of thread count.

**Core**
- `harmonize(z, batches, ...)` integration API and `HarmoniaBackend.run(adata, ...)` AnnData adapter (`obsm["X_integrated"]`).
- Native C++17/OpenMP kernel (AVX2/FMA tiled dot products, vectorised softmax, deterministic fixed-block reductions, `harmonia_run` C ABI) with a pure-Python fallback used automatically when the compiled library is absent.
- Harmony-style model: soft spherical k-means with batch-diversity penalty and cluster-specific ridge correction. Defaults: fixed `lamb=1.0`, classic `(E/O)^theta` penalty, 3–5 outer iterations via adaptive early stopping (`max_iter_harmony=8` cap, `tol_harmony=0.05`, `tol_delta_harmony=0.005`), `init_max_cells=50000`.
- Optional algorithmic controls: dynamic ridge penalty (`lambda_mode="auto"`, `alpha`), `batch_prune`, bounded `penalty="stabilized"`, `init_max_cells`, `target="residual"`.
- Deterministic per seed and thread-count invariant (1/4/8/16/64 threads); adaptive default thread policy (16 / 32 / 64 threads for n < 100k / >= 100k / >= 500k).

**Diagnostics and derived APIs**
- Convergence guard and QC (`qc=True` by default): `metadata["qc"]` with stop reason, convergence flag, deterministic 512-cell residual batch-mixing diagnostics (`same_batch_fraction_before/after`, `recovered`, `under_corrected`, `warnings`).
- Audit-grade provenance (opt-in `provenance=True`): SHA-256 input/embedding hashes, canonical configuration hash, package version, schema; `verify(result, z, batches)`.
- Multi-covariate integration: `harmonize_multi(z, factors, vars_use=[...], method="sequential")` with per-variable QC; AnnData `vars_use=[...]`.
- Reference projection: `fit_reference(z, batches)` -> `ReferenceModel` (`transform`, `save`, `load`) via `harmonia_run_ex` / `harmonia_project`; C ABI header `csrc/mxharmonia.h`; optional reticulate-based R wrapper `R/mxharmonia.R`.

**Benchmarks (Linux server, 16 threads)**
- Speed: 0.114 s (PBMC 12k), 0.289 s (spleen/lymph 30k), 0.329 s (PBMC 40k); synthetic 1M cells 5.22 s at 16 threads / 3.46 s at 64 threads, peak RSS 1.54 GB.
- Against `harmonypy` 2.1.0 defaults (5 seeds): ARI 0.542 vs 0.531 (PBMC 12k), 0.510 vs 0.443 (spleen/lymph 30k), 0.514 vs 0.490 (PBMC 40k), 0.720 vs 0.717 (weak-batch control); integration 2.4–4.6x faster on 12k–40k.
- `qc=True` adds ~10–20 ms per call; `provenance=True` adds ~0.02 s at 12k and ~1.9 s at 1M cells (SHA-256). See `docs/benchmarks.md`.

**Tests**
- 21 pytest tests cover validation, determinism, thread invariance, batch-shift reduction, AnnData adapter, pure-Python fallback, optional algorithmic controls, QC/under-correction guard, provenance/verify, multi-covariate integration, and reference fit/transform/save/load (Windows and Linux, native and fallback paths).
