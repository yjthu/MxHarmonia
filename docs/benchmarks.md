# Benchmarks and validation

Numbers below are from our benchmark runs on a Linux server (x86-64, 128 cores; 16 threads unless stated). Unless noted, times are integration-call wall-clock seconds measured around the public API. `harmonypy` (GPL-3.0) is used **only as an external comparison baseline**; it is not a dependency and is not imported by MxHarmonia.

Release **0.1.0** is the first formal release and corresponds to the final pre-release development
build (labelled v0.7.0 in the historical development tables below; earlier labels v0.3.0–v0.6.0 refer to
pre-release snapshots of the kernel). All benchmark numbers are unchanged.

Evaluation pipeline for labelled-data quality: `log1p normalisation (1e4) → PCA (top 2000 HVGs, 30 PCs) → integration embedding → exact kNN (k=15) → GVE-Leiden (resolution 1.0, single thread)` for downstream clustering metrics (ARI/NMI/purity against dataset labels). Same pipeline and graph parameters across all methods within a dataset. Multi-seed runs use seeds `0..N-1` with identical seeds across methods.

## 0. v0.5.0 kernel optimisation (same taxonomy and data as below)

v0.5.0 changes the native kernel implementation only (same algorithm and defaults): AVX2/FMA tiled dot products and vectorised softmax `exp`/normalise; adaptive deterministic block grids (block count depends only on `n`, targeting ≥128 blocks so centroid/penalty/statistics reductions use all threads on 10k–100k datasets); float partial centroid accumulation (≤2048-cell blocks, merged in double); vectorised k-means++/Lloyd initialisation; fused max-difference computation; uninitialised buffers first-touched in parallel (NUMA-friendly); caller output buffer reused as the working corrected embedding (saves `n×d` doubles). Compile scripts enable AVX2 (`-march=native`, `/arch:AVX2`); a scalar fallback exists when compiled without it.

**Equivalence:** on the five golden configurations (default, residual target, classic 2-iteration, dynamic-λ+stabilized+pruning, dynamic-λ), embeddings differ from v0.4.0 by ≤3e-6 absolute (≤8e-7 relative) due to FMA contraction, exp polynomial (~1e-7) and partial-sum grouping. 5-seed downstream metrics are identical to 4 decimals on PBMC 12k, PBMC 40k and weak-batch control; on mouse spleen/lymph 2 of 5 seeds change their GVE-Leiden clustering (mean ARI 0.4909 → 0.5096, still 5/5 seeds above harmonypy).

**Speed (server, warm 3-run medians, 16 threads; harmonypy = 2.1.0 default `ncores=0`):**

| Dataset | v0.4.0 | **v0.5.0** | speed-up | harmonypy 2.1.0 | v0.5 vs harmonypy |
|---|---:|---:|---:|---:|---:|
| PBMC 12k | 0.447 s | **0.116 s** | 3.9× | 0.527 s | 4.6× |
| Spleen/lymph 30k | 0.994 s | **0.310 s** | 3.2× | 1.172 s | 3.8× |
| PBMC 40k | 0.859 s | **0.330 s** | 2.6× | 0.915 s | 2.8× |
| Weak-batch PBMC 12k | 0.203 s | **0.061 s** | 3.3× | 0.148 s | 2.4× |
| Synthetic 100k (16 t) | 1.732 s | **0.703 s** | 2.5× | 1.54 s (128 t) / 1.48 s (16 t) | 2.2× |
| Synthetic 500k (16 t / 64 t) | 6.421 s (16 t) | **2.99 s / 1.81 s** | 2.1× (16 t) | 3.97 s (128 t) / 4.23 s (16 t) | 2.2× (64 t) |
| Synthetic 1M (16 t / 64 t) | 11.85 s* (16 t) / 7.94 s (64 t) | **5.65 s / 3.39 s** | 2.1× / 2.3× | 6.08 s (128 t) / 7.73 s (16 t) | 1.79× (64 t) / 1.37× (16 t vs 16 t) |

\* v0.4.0 1M at 16 threads (adaptive default, 3 iterations). Peak RSS at 1M (fresh subprocess, including input and output arrays): v0.4.0 1.75 GB → **v0.5.0 1.54 GB** (harmonypy 1.50 GB); elapsed: 3.39 s at 64 threads (v0.4.0 7.94 s).

**Determinism:** same seed repeated → bitwise identical; threads 1 vs 16 vs 64 → bitwise identical (100k cells, default and optional modes). The block grid is a function of `n` only.

## 0b. v0.6.0 — bitwise-equivalent refinements

v0.6.0 keeps the v0.5.0 algorithm and kernel unchanged in results: **golden embeddings are bitwise identical to v0.5.0 on Windows and Linux** (5 configurations: default, residual target, classic 2-iteration, dynamic-λ + stabilized + pruning, dynamic-λ; `max_abs_diff = 0.0`). Changes: diversity-penalty O accumulation fused into the softmax pass and into each penalty-apply pass (same fixed block grid and cell order); adaptive default thread count (`threads=None`: 16 for n<100k, 32 for n≥100k, 64 for n≥500k; results are thread-invariant, so this is purely a speed policy).

| Dataset | v0.5.0 | **v0.6.0** |
|---|---:|---:|
| PBMC 12k (16 t) | 0.116 s | **0.114 s** |
| Spleen/lymph 30k (16 t) | 0.310 s | **0.289 s** |
| PBMC 40k (16 t) | 0.330 s | **0.329 s** |
| Weak-batch 12k (16 t) | 0.061 s | **0.060 s** |
| Synthetic 500k (16 t / 64 t) | 2.99 / 1.81 s | **2.79 / 1.76 s** |
| Synthetic 1M (16 t / 64 t) | 5.65 / 3.39 s | **5.22 / 3.46 s** (default 64 t: **3.21 s**) |

Release 0.1.0 adds QC diagnostics by default (`qc=True`, adds ~10–20 ms per call on the benchmark server) and opt-in provenance hashing (`provenance=True`: ~0.02 s at 12k, ~1.9 s at 1M cells with SHA-256 on the 2016 server CPU). Neither changes the embedding (golden checks still bitwise identical to the previous pre-release build).

Tried and dropped because they were neutral or broke bitwise equality: register-tiled centroid kernel (no measurable gain; Windows rounding differed by ≤1.4e-6), float statistics accumulation (changed results). Remaining strict-equivalence headroom is modest (~1.1–1.3× at best, e.g. AVX-512 dispatch on newer CPUs); larger gains require fewer passes or block/float16 storage and therefore a quality-revalidated fast mode (see `docs/method.md` for defaults).

## 1. Quality — v0.3.0 default vs v0.4.0 default (5 seeds each)

- **v0.3.0 default (classic):** fixed λ=1, classic `(E/O)^θ` penalty, 2 outer iterations (early stop `tol_harmony=0.05`).
- **v0.4.0 default:** fixed λ=1, classic penalty, adaptive convergence (`max_iter_harmony=8` cap; early stop when `rel_corr < 0.05` or the round-to-round change in `rel_corr` < `0.005`), initialization cap `init_max_cells=50000` (inactive for datasets ≤50k cells).

| Dataset | Method | iters | same-label nbr | same-batch nbr | iLISI↑ | cell-type sil. | ARI | NMI | purity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PBMC 12k, 4 batches, 8 labels | v0.3 classic (2 it) | 2.0 | 0.8765 | 0.3741 | 0.5862 | 0.2434 | 0.5407 ± 0.0205 | 0.6882 | 0.8431 |
| | **v0.4 default** | 3.0 | 0.8764 | 0.3750 | 0.5859 | 0.2432 | **0.5424 ± 0.0229** | 0.6863 | 0.8414 |
| Mouse spleen/lymph 30,474 cells, 4 batches, 27 labels | v0.3 classic (2 it) | 2.0 | 0.7757 | 0.3588 | 0.5391 | 0.0269 | 0.4741 ± 0.0539 | 0.6379 | 0.7024 |
| | **v0.4 default** | 4.4 | **0.7811** | **0.2938** | **0.6015** | **0.0299** | **0.4909 ± 0.0340** | **0.6471** | **0.7037** |
| PBMC 40,000 cells, 8 batches, 8 labels | v0.3 classic (2 it) | 2.0 | 0.8890 | 0.2344 | 0.4703 | 0.2366 | 0.4843 ± 0.0266 | 0.6608 | 0.8289 |
| | **v0.4 default** | 3.0 | 0.8883 | 0.2370 | 0.4675 | 0.2360 | **0.5144 ± 0.0343** | **0.6674** | **0.8314** |

- Integration time for the default: PBMC 12k ~0.48 s (vs 0.35 s for 2 iters), spleen 30k ~1.12 s (vs 0.60 s), PBMC 40k ~0.92 s (vs 0.70 s) — still a small fraction of the 12–203 s preprocessing on these datasets, and still faster than or on par with `harmonypy` 2.1.0 defaults on the same load (0.55 s / 1.30 s / 0.90 s in the re-measured run).
- On spleen/lymph the extra iterations materially improve batch mixing and label-neighbour preservation (iLISI +0.062, same-batch nbr 0.359 → 0.294 toward the random ideal ~0.25), with higher ARI/NMI; PBMC 12k is neutral and PBMC 40k ARI improves (+0.030 mean).
- Weak-batch control (2-batch PBMC 11,990 cells × 3,346 genes, 9 labels): both versions stop after 1 iteration and are equivalent (ARI 0.720, same-label nbr 0.9460, iLISI 0.7346).

### Optional algorithmic modes (3–5 seeds)

| Mode | Key behavior | PBMC 12k ARI | Spleen 30k ARI | PBMC 40k ARI | Synthetic rare-type U self-neighbour |
|---|---|---:|---:|---:|---:|
| v0.3 classic 2 it (fixed λ=1) | strong correction | 0.5407 (5 seeds) | 0.4741 (5) | 0.4843 (5) | 0.203 / 0.193 |
| **v0.4 default** | adaptive 3–5 it, fixed λ | 0.5424 (5) | 0.4909 (5) | 0.5144 (5) | ~classic level |
| `lambda_mode="auto", alpha=0.1`, 4 it, prune 1e-5 | dynamic per-cluster-batch λ | 0.5224 (5) | **0.5183** (5) | 0.4921 (5) | 0.214 / 0.236 |
| `lambda_mode="auto", alpha=0.2`, `penalty="stabilized"`, 2 it | conservative over-correction guard | **0.5470** (3) | 0.3733 (3) | 0.4996 (3) | **0.339 / 0.306** |
| `lambda_mode="auto", alpha=0.2`, stabilized, 10 it (`tol=0.01`) | Harmony2-like, 4–6× slower | 0.5258 (3) | 0.4566 (3) | 0.4803 (3) | not tested |

- **Dynamic ridge penalty** (`alpha * E_kb`, `E_kb = n_k n_b / n`) suppresses corrections for spurious soft assignments (small `O_kb` vs `E_kb`). With `alpha=0.1` and 4 iterations it matches or exceeds classic modes on most metrics; on mouse spleen/lymph it gives the highest ARI/NMI among tested modes. With `alpha=0.2` and only 2 iterations it under-corrects strong batch structure (spleen iLISI 0.344 vs 0.602 for v0.4 default), so it is not the default.
- **Stabilized penalty** `((E+1)/(O+E+1))^θ` bounds extreme penalties when a batch is absent from a cluster. On the synthetic stress test (imbalanced batches 2400/900/500 plus a population unique to the smallest batch), it strongly protects the batch-unique population (U self-neighbour fraction 0.34 vs 0.20 for classic) and improves shared-label neighbour fraction, at the cost of weaker mixing on some datasets. Exposed as an opt-in conservative mode.
- **Batch pruning** (`batch_prune`, e.g. `1e-5`) skips cluster-batch pairs with negligible soft share; a numerical safeguard.
- **`alpha=0.05` with 4 iterations** behaves close to classic 4-iteration results on PBMC 12k and spleen (same-label nbr 0.8769/0.7813; iLISI 0.584/0.601).

## 2. Large-atlas performance and memory (synthetic scale test)

Synthetic embedding: `d=30`, 24 Gaussian cell types + per-batch shifts, `K=100`, `seed=0`, 16 threads. Each run is a fresh subprocess; peak RSS (`VmHWM`) includes the loaded input array (n×30 float64) and output. `old v0.3.0` is the previous compiled kernel; `new iso` = new kernel forced to identical semantics (fixed λ, classic penalty, 2 iterations, full initialization) to isolate engineering gains; `v0.4 default` = adaptive convergence, `init_max_cells=50000`.

| Cells (batches) | Old v0.3.0 (2 it) | New iso (2 it, full init) | v0.4 default (3–5 it, init cap) | Speedup old → v0.4 |
|---|---:|---:|---:|---:|
| 100,000 (10) | 2.233 s / 219.7 MB | 1.400 s / 210.3 MB (1.59×) | 1.732 s / 208.7 MB | **1.29×** |
| 500,000 (10) | 11.848 s / 946.7 MB | 6.401 s / 897.7 MB (1.85×) | 6.421 s / 898.5 MB | **1.85×** |
| 1,000,000 (10) | 26.757 s / 1,850.7 MB | 13.678 s / 1,755.4 MB (1.96×) | 14.182 s / 1,752.8 MB | **1.89×** |
| 300,000 (100) | 7.999 s / 802.6 MB | — | 4.106 s / 855.4 MB | **1.95×** |

- Engineering changes: deterministic block-tiled centroid and batch-statistics reductions (fixed cell blocks, fixed merge order), batch-major correction layout, reuse of the normalized working buffer, and sub-sampled k-means initialization for large `n`. At 1M cells this cuts kernel time ~2× at equal semantics and peak RSS by ~5% (~98 MB), while the default (3–5 iterations instead of 2) is still ~1.9× faster than v0.3.0 because initialization is no longer a bottleneck.
- Determinism and numerical equivalence: old vs new-iso outputs differ only by floating-point summation order (`max_abs_diff` 6.4e-4 at 100k, 1.1e-2 at 500k, 2.4e-3 at 1M on embeddings with unit-scale coordinates). On the 100k dataset, default mode with 1 thread vs 16 threads is **bitwise identical** (14.4 s vs 1.74 s, 8.3× thread scaling); dynamic-λ mode with 4 vs 16 threads is also bitwise identical.
- For very large batch counts, per-block statistics memory grows as `O(K·B·d)` (budgeted ~192 MB partials); the 300k × 100-batch case adds ~53 MB peak RSS and still runs ~2× faster than v0.3.0.
- Note: the `v0.4 default` column was measured with the pre-release 4-iteration default. With the final adaptive stop (3 iterations on this synthetic generator) the 1M case takes ~11.9 s at 16 threads and ~8.0 s at 64 threads; see section 3 for the like-for-like comparison against `harmonypy` 2.1.0 at 0.5–1M.

## 3. Head-to-head vs harmonypy 2.1.0 (5 seeds, same embeddings and metrics)

`harmonypy` 2.1.0 defaults (its C++/OpenMP backend, `ncores=0`, adaptive λ, up to 10 outer iterations) vs MxHarmonia v0.4.0 defaults on identical cached PCA embeddings, seeds 0–4, metrics from the same kNN (k=15) + GVE-Leiden pipeline:

| Dataset | Method | ARI | NMI | iLISI↑ | same-label nbr | same-batch nbr | time |
|---|---|---:|---:|---:|---:|---:|---:|
| PBMC 12k (4 batches, 8 labels) | harmonypy 2.1.0 | 0.5308 ± 0.0141 | **0.6918** | 0.5617 | **0.8820** | 0.3971 | 0.527 s |
| | MxHarmonia v0.4 | **0.5424** ± 0.0229 | 0.6863 | **0.5859** | 0.8764 | **0.3750** | **0.447 s** |
| Mouse spleen/lymph 30,474 (4 batches, 27 labels) | harmonypy 2.1.0 | 0.4427 ± 0.0297 | 0.6182 | 0.4338 | 0.7767 | 0.4217 | 1.172 s |
| | MxHarmonia v0.4 | **0.4909** ± 0.0340 | **0.6471** | **0.6015** | **0.7811** | **0.2938** | **0.994 s** |
| PBMC 40k (8 batches, 8 labels) | harmonypy 2.1.0 | 0.4897 ± 0.0125 | **0.6702** | 0.4529 | **0.8966** | 0.2487 | 0.915 s |
| | MxHarmonia v0.4 | **0.5144** ± 0.0343 | 0.6674 | **0.4675** | 0.8883 | **0.2370** | **0.859 s** |
| Weak-batch PBMC 12k (2 batches, 9 labels) | harmonypy 2.1.0 | 0.7174 ± 0.0126 | **0.8176** | **0.7436** | 0.9460 | 0.5519 | **0.148 s** |
| | MxHarmonia v0.4 | 0.7198 ± 0.0024 | 0.8162 | 0.7346 | 0.9460 | 0.5549 | 0.203 s |

- Paired per-seed ARI differences (MxHarmonia − harmonypy): PBMC 12k +0.0116 (4/5 seeds higher), spleen +0.0482 (5/5), 40k +0.0247 (3/5), weak +0.0025 (2/5). NMI: −0.0055 / +0.0290 / −0.0028 / −0.0014.
- Reading: batch mixing (iLISI) is higher on the three multi-batch datasets and ARI is higher on average (consistently on spleen/lymph); label-neighbour purity is marginally lower on PBMC 12k/40k (−0.006 to −0.008), i.e. the correction is slightly stronger, with no over-mixing (same-batch nbr stays above the random ideal 0.25/0.125). On weak-batch data the two are equivalent in quality.
- Speed (same session, 12k–40k, warm 3-run medians): default is 1.07–1.18× faster on three datasets and ~0.73× (slower) on the small weak-batch control. The fixed-λ 2-iteration mode is 1.34–2.26× faster than harmonypy defaults, but it is not the v0.4 default.
- Determinism: `harmonypy` 2.1.0 is also deterministic per seed and invariant to `ncores` (0/1/4 identical on PBMC 12k), so determinism is not a differentiator against 2.x.
- Large synthetic scale (same generator, 10 batches, `K=100`; harmonypy default = 128 threads, MxHarmonia = 64 threads, medians of 3): 500k cells — harmonypy 3.97 s / 800 MB vs MxHarmonia 4.33 s / ~898 MB; 1M cells — harmonypy 6.08 s / 1,495 MB vs MxHarmonia 7.97 s / ~1,753 MB (MxHarmonia 16 threads: ~11.9 s at the adaptive default; harmonypy 16 threads: 7.7 s). At this scale `harmonypy` 2.x's C++ core is at least as fast and uses less memory; the ~1.9× gain in section 2 is relative to MxHarmonia v0.3.0, not to harmonypy.
- Absolute seconds vary with machine/load (earlier measurements on an idle server gave 0.153 s for the fixed-λ 2-iteration 12k path); use the paired ratios above when comparing implementations. Early harmonypy 0.x (pure NumPy) was much slower; the baseline here is already the C++-accelerated `harmonypy` 2.1.0. Among the optional modes, `auto + stabilized + 10 iterations` costs 4–6× more time (e.g. 2.3 s vs 0.57 s at 12k) without a quality advantage in our tests.

## 4. Determinism

| Check | Result |
|---|---|
| Same seed, repeated call (Python & native) | bitwise identical (`max_abs_diff = 0.0`) |
| Native threads 1 / 4 / 8 / 16, default and optional modes | bitwise identical (block reductions fixed by cell blocks, not thread count) |
| Different seeds | differ (k-means initialization changes local optimum; expected) |
| Native vs Python path | distribution-level parity; use `init_mode="sklearn"` to pass Python centres into the native kernel |
| Native v0.3.0 vs v0.4.0 classic 2-iteration | max_abs_diff ~1e-6 to 1e-2 depending on n (float summation order only) |

## 5. Spatial compatibility sanity (CosMx 6K, from v0.3.0 validation)

An in-house CosMx run (5,757 cells, 30 PCs, 10 FOVs as technical batch, 10 marker-score proxy labels; compatibility check only, not an accuracy claim):

| Method | same-label nbr | same-FOV nbr (random ideal 0.1093) | FOV iLISI↑ | silCelltype |
|---|---:|---:|---:|---:|
| Unintegrated PCA | 0.1727 | 0.1266 | 0.5307 | −0.0869 |
| harmonypy baseline | 0.1725 | 0.0922 | 0.5792 | −0.0852 |
| MxHarmonia C++ | 0.1734 | 0.0987 | 0.5602 | −0.0843 |

## 6. Interpretation and limits

- **Default choice:** PBMC 12k and 40k and the weak-batch control show no regression from adaptive 3–5 iterations; mouse spleen/lymph improves on mixing, label-neighbour preservation and ARI/NMI. Optional dynamic-λ and stabilized-penalty modes are non-inferior in some settings but dataset-dependent; they are opt-in with documented trade-offs.
- **Seed variance dominates small ARI differences:** e.g. 12k ARI std ~0.02, spleen ~0.03–0.05 across 5 seeds. Differences under ~0.02 ARI should not be over-interpreted without more seeds or additional datasets.
- **Defaults were selected after observing the 4-batch PBMC 12k benchmark**; metrics on that dataset are optimistic for model selection and need held-out confirmation.
- **Coverage:** three labelled datasets (two human PBMC scRNA + one mouse spleen/lymph) plus a weak-batch control and one CosMx spatial sanity check; no Xenium or Visium labelled batch benchmark yet. All labels are dataset annotations, not re-annotated gold standards.
- **Scale:** synthetic 100k–1M cells for runtime/memory; biological accuracy at 100k+ cells not evaluated. Multi-covariate integration is not implemented.
- **v0.5.0:** dominant remaining costs at 1M cells are the inner k-means assignments (dot products + softmax), centroid reduction and the diversity-penalty passes; peak memory is dominated by the two dense `n×K` responsibility matrices (0.8 GB at 1M cells, K=100). Sparse/blocked responsibility storage is the main remaining lever for memory.
