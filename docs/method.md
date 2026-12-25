# Method

MxHarmonia embeds a PCA representation of cells into a batch-corrected shared space. It follows the method idea published by Korsunsky et al. (*Nature Methods* 2019, "Fast, sensitive and accurate integration of single cell data with Harmony"). It is an independent implementation written from the published description: it imports neither `harmonypy` nor `harmony`, and contains no copied source code.

## Algorithm

Given a PCA embedding `Z ∈ R^{n×d}` and batch labels `φ`:

1. **Initialisation.** L2-normalise rows of `Z`; initialise `K` spherical centroids by k-means (`K = min(100, round(n/30))` by default). The native kernel uses a deterministic xorshift k-means++ with local trials; `init_mode="sklearn"` lets you pass scikit-learn KMeans centres instead. The pure-Python path uses scikit-learn KMeans seeds.
2. **Maximum-diversity soft clustering.** Assign each cell softly to clusters with `R ∝ exp(-d²/σ)` on the cosine-normalised embedding, then apply a batch-diversity penalty that pushes per-cluster batch composition toward global batch proportions: `F ∝ (E/O)^θ` (`E = outer(batch_proportions, cluster_mass)`, `O = batch^T R`), 2 fixed-point passes by default. Repeat centroid updates (`R` re-assignment) 4 times per outer iteration.
3. **Cluster-specific ridge correction.** For each cluster `k` and batch `b`, compute the weighted batch-mean deviation from the cluster mean and shrink it by `n_kb / (n_kb + λ)`. Each cell subtracts the responsibility-weighted sum of its batch's corrections for each cluster, computed from the **original** PCA embedding (`target='orig'`, default) so corrections do not accumulate across outer iterations.
4. **Outer iterations.** Repeat steps 2–3 (cap `max_iter_harmony=8`). Stop early when the relative correction norm falls below `tol_harmony=0.05` (weak batch effects finish after 1 round) or when its change between consecutive rounds falls below `tol_delta_harmony=0.005` (the correction trajectory has plateaued). In our datasets this adaptive rule runs 3 rounds on PBMC 12k/40k, 4–5 on mouse spleen/lymph, and 1 on weak-batch data, capturing the mixing gain of multi-round convergence without a fixed 2× cost.

Default parameters: `theta=2.0`, `lambda_mode='fixed'` with `lamb=1.0`, `batch_prune=0.0`, `penalty='classic'`, `sigma=0.1`, `passes=2`, `max_iter_harmony=8` (cap), `max_iter_kmeans=4`, `tol_harmony=0.05`, `tol_delta_harmony=0.005`, `tol_kmeans=1e-3`, `init_max_cells=50000`. Defaults were selected on the 4-batch PBMC 12k benchmark and re-checked on mouse spleen/lymph 30k, PBMC 40k and a weak-batch PBMC 12k control; see `docs/benchmarks.md` for the sensitivity notes and seed variance.

## Algorithmic variants and defaults

The default path (v0.1.0) uses fixed `lamb=1.0` with adaptive early stopping (cap 8, typically 3–5 outer iterations); optional variants can be enabled individually or combined:

- **Dynamic ridge penalty (`lambda_mode="auto"`, `alpha`, default `alpha=0.1`)**: instead of a fixed `lamb=1`, the per-cluster-per-batch penalty is `alpha * E_kb`, where `E_kb = n_k * (n_b / n)` is the expected soft cell count under batch/cluster independence. This suppresses corrections for spurious soft assignments (small observed `O_kb` relative to `E_kb`) while leaving well-supported cluster-batch pairs nearly unchanged. In our benchmarks it improved rare-population protection and ARI on the mouse spleen/lymph dataset but slightly lowered ARI on PBMC 12k/40k, so it remains opt-in (`alpha=0.1` recommended; `alpha=0.2` without extra iterations under-corrects strong batch effects).
- **Batch pruning (`batch_prune`, default `0.0` = off; e.g. `1e-5`)**: skip the correction for a cluster-batch pair when its soft share of the batch (`O_kb / n_b`) is below the threshold, as a numerical safeguard.
- **Stabilized diversity penalty (`penalty="stabilized"`, default `"classic"`)**: replaces `(E/O)^theta` with the bounded, scale-invariant factor `((E+1)/(O+E+1))^theta`. This protects batch-unique populations (see the synthetic stress test in `docs/benchmarks.md`) but weakens batch mixing on some datasets, so it is an opt-in conservative mode rather than the default.
- **Initialization subsampling (`init_max_cells`, default `50000`)**: for large atlases, k-means++/Lloyd initialization is computed on a deterministic strided subsample of at most `init_max_cells` cells, while clustering/correction iterations always use all cells. Results for datasets at or below the cap are unchanged; for million-cell atlases this removes initialization as a bottleneck. Set `0` to use all cells.

To reproduce the original fixed 2-iteration defaults exactly: `lambda_mode="fixed", lamb=1.0, batch_prune=0.0, penalty="classic", max_iter_harmony=2, init_max_cells=0`.

## Quality guard, provenance and derived APIs (v0.1.0)

- **QC**: after integration the deterministic sample of ≤512 strided cells is used to estimate the same-batch kNN fraction (k=15) before and after, relative to the random-mixing ideal `sum_b p_b^2`. `recovered = 1 - excess_after / excess_before`; `under_corrected` is raised when `excess_before >= 0.03` and `recovered < 0.5` (or excess did not decrease). The stop reason is derived from `iters_run` vs `max_iter_harmony` and the last `rel_corr` vs `tol_harmony`. Diagnostics never change the embedding.
- **Provenance**: SHA-256 over the canonical little-endian float64 C-order input and output arrays, plus SHA-256 over the canonical JSON of the result-affecting parameters (threads excluded because results are thread-invariant). `verify()` recomputes and compares these hashes and optionally the batch labels.
- **Multi-covariate**: `harmonize_multi(z, factors, vars_use, method='sequential')` runs the single-covariate kernel once per variable, feeding the corrected embedding into the next variable. This is a practical approximation of joint multi-covariate Harmony (each step is the exact single-variable model; the output is not identical to a joint ridge model). Per-variable QC is reported in `metadata['qc']['batch_factors']`.
- **Reference projection**: `fit_reference` exports the final normalized centroids `Y` and cluster/batch corrections `delta` from the kernel (`harmonia_run_ex`) and `ReferenceModel.transform` applies `z' = z - sum_k R_k(Y, z) delta[b, k]` with the same softmax kernel and correction formula (`harmonia_project`). It is a one-step projection using the fitted last-round model, not a replacement for re-integration; only `target='orig'` is supported and batch labels must be among the reference levels.

## Determinism and parallelisation

- The native kernel (C++17 + OpenMP, plain C ABI) parallelises over cells and clusters while keeping per-element accumulation order fixed. Centroid updates, batch statistics and penalty totals use **fixed cell blocks and fixed block-merge order** whose block count is a function of `n` only (never of the thread count), so results are independent of thread count (tested 1, 4, 8, 16, 64 threads) and bitwise identical for the same seed. With AVX2/FMA available, dot products and softmax are vectorised; every lane keeps the same per-element operation order, so the vector path is thread-invariant.
- For large atlases the native kernel avoids extra `n×K×d` passes over the embedding by reducing block-local partial sums (centroids and per-cluster/batch statistics) in a cache-friendly layout; the pure-Python fallback uses NumPy float32 for clustering and float64 for the correction, and is deterministic for a fixed seed and platform.
- Results are reproducible per seed, not seed-invariant: k-means initialisation changes the local optimum. `init_mode="sklearn"` reproduces the Python-path initialisation inside the C++ kernel.
- The native kernel is the default path when its shared library is present; otherwise `harmonize` falls back to Python automatically (metadata `kernel="python"`).

## Scope and non-goals

- Input is a PCA embedding plus one batch column. Multi-covariate integration, graph-based outputs and expression-layer correction are not provided.
- Correcting the PCA embedding is appropriate before neighbour search/clustering. Do not use corrected values for differential expression; count/expression layers are untouched.
- The method is not a substitute for sound preprocessing (normalisation, HVG selection, PCA). Batch-inappropriate preprocessing (e.g. batch-wise gene scaling) can bias integration.

## Lineage and credits

The method is due to Korsunsky, Millard, Fan, Slowikowski, Zhang, Wei, Baglaenko, Brenner, Loh and Raychaudhuri (*Nature Methods* 16, 1289–1296, 2019; doi:10.1038/s41592-019-0619-0). Their original implementation is available under GPL-3.0 as the R package `harmony` and the Python port `harmonypy`; those are distinct projects and are not dependencies of MxHarmonia.

MxHarmonia is an independent clean-room implementation released under Apache-2.0. It is not affiliated with, sponsored by, or endorsed by the original authors or project.
