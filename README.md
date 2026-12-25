# MxHarmonia

**Deterministic, clean-room batch integration for single-cell embeddings — with a native C++/OpenMP core and a pure-Python fallback.**

MxHarmonia implements the Harmony-style integration method (Korsunsky et al., *Nature Methods* 2019) as an **independent, from-scratch implementation** released under **Apache-2.0**. It is not a wrapper around `harmonypy` or `harmony`, has no GPL dependency, and is not affiliated with or endorsed by the original Harmony project.

- **Clean-room & permissively licensed** — Apache-2.0; own C++17/OpenMP kernel + own Python implementation; no third-party GPL code.
- **Deterministic** — same seed gives a bitwise-identical embedding; results are **independent of thread count** (1 / 4 / 8 / 16 / 64 threads tested, including at 100k cells). Golden tests confirm bitwise-identical output on Windows and Linux.
- **Improved default convergence** — adaptive early stopping runs 3–5 outer iterations only as needed; compared with a fixed 2-iteration default, 5-seed benchmarks improve ARI on mouse spleen/lymph (0.474 → 0.491) and PBMC 40k (0.484 → 0.514), with neutral PBMC 12k (0.541 → 0.542).
- **Fast** — native kernel: 0.11 s (PBMC 12k), 0.29 s (spleen 30k), 0.33 s (PBMC 40k) at 16 threads — **2.8–4.6× faster than `harmonypy` 2.1.0 defaults**; 1M synthetic cells in **5.2 s (16 threads) / 3.5 s (64 threads)**, ~3.2 s with the adaptive default thread count (64 threads), peak RSS 1.54 GB.
- **Head-to-head vs `harmonypy` 2.1.0** — 5-seed quality is equal or better (ARI 0.542 vs 0.531 on PBMC 12k, 0.510 vs 0.443 on mouse spleen/lymph, 0.514 vs 0.490 on PBMC 40k, 0.720 vs 0.717 on a weak-batch control), and faster at every tested scale including 1M synthetic cells (5.2 s at 16 threads / 3.5 s at 64 threads vs 6.1 s for harmonypy defaults at 128 threads and 7.7 s at 16 threads). See `docs/benchmarks.md`.
- **Optional algorithmic controls** — dynamic per-cluster-per-batch ridge penalty (`lambda_mode="auto"`), batch pruning (`batch_prune`), stabilized bounded diversity penalty (`penalty="stabilized"`), and initialization subsampling (`init_max_cells`).
- **Batteries-included fallback** — pure-Python path works without compiling anything; native kernel auto-detected when present.
- **Convergence guard & QC** — every result carries `metadata['qc']`: stop reason, convergence flag, and residual batch-mixing diagnostics on a deterministic sample (before/after same-batch neighbour fraction, recovered fraction, `under_corrected` flag + warnings). Catches the silent under-correction that fixed-tolerance stopping can produce on hard multi-batch data.
- **Audit-grade provenance** — `metadata['provenance']` records SHA-256 of the canonical input and embedding arrays, a config hash and the package version; `verify(result, z, batches)` re-checks them. Combined with deterministic, thread-invariant results this gives bit-reproducible, auditable runs.
- **Multi-covariate integration** — `harmonize_multi(z, factors, vars_use=[...])` (or `vars_use` in `HarmoniaBackend.run`) integrates donor / technology / site sequentially, with per-variable QC.
- **Reference projection** — `fit_reference(z, batches)` fits a reusable `ReferenceModel` (centroids + cluster/batch corrections); `model.transform(z_new, batches_new)` projects new cells in O(n_new·K·d) without refitting (save/load supported).

> Algorithmic lineage: method idea follows Harmony (Korsunsky et al., *Nature Methods* 2019). This repository is an independent implementation written from the published method description; it does not import, copy, or redistribute `harmony` / `harmonypy` source code. `harmonypy` is referenced only as an external speed/quality baseline in benchmark comparisons and is not a dependency.

## Installation

```bash
git clone https://github.com/yjthu/MxHarmonia.git
cd MxHarmonia
pip install -e ".[all]"      # numpy + optional anndata/pandas/scikit-learn + pytest
```

Dependencies: `numpy` (core). Optional: `anndata` + `pandas` for the `HarmoniaBackend.run(adata)` adapter; `scikit-learn` for the pure-Python centroid initialisation and `init_mode="sklearn"`.

Build the native kernel (optional, recommended):

```bash
# Linux / macOS
bash scripts/build_harmonia_core.sh       # -> src/mxharmonia/_native/libharmonia_core.so

# Windows (x64 Native Tools Command Prompt or VS BuildTools environment)
scripts\build_harmonia_core.bat           # -> src\mxharmonia\_native\harmonia_core.dll
```

The native kernel uses an AVX2/FMA vector path when compiled with AVX2 enabled (the bundled build scripts do this: `-march=native` on Linux/macOS, `/arch:AVX2` on Windows). To build for an older CPU without AVX2, compile `harmonia_core.cpp` without those flags: the scalar fallback path is selected automatically at compile time.

If no compiled library is found, MxHarmonia silently uses the pure-Python implementation (metadata `kernel="python"`). Set `MXHARMONIA_CORE=/path/to/library` to point at a custom build.

## Quick start

### 1) Plain arrays (`harmonize`)

```python
import numpy as np
from mxharmonia import harmonize

# Z: (n_cells, n_dims) PCA embedding; batches: length-n_cells labels
result = harmonize(Z, batches, nclust=100, seed=0)
Z_corrected = result.embedding          # (n_cells, n_dims) float64
print(result.metadata["kernel"])        # "cpp" or "python"
print(result.metadata["iters_run"], result.metadata["elapsed_sec"])
```

### 2) AnnData adapter (`HarmoniaBackend`)

```python
from mxharmonia import HarmoniaBackend

backend = HarmoniaBackend()
out = backend.run(adata, batch_key="batch", params={"nclust": 100}, seed=0)
adata.obsm["X_integrated"] = out.embedding   # input adata is not modified by MxHarmonia
```

`adata` must contain `obsm["X_pca"]` and a batch column in `obs` (at least 2 batches).
MxHarmonia corrects the PCA embedding only; it does **not** modify count/expression layers.

### Common parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `theta` | `2.0` | Batch-diversity penalty strength |
| `sigma` | `0.1` | Soft-clustering bandwidth |
| `nclust` | `min(100, round(n/30))` | Number of soft clusters `K` |
| `max_iter_harmony` | `8` (cap) | Outer iteration cap; adaptive early stopping typically uses 3–5 (1 for weak batches) |
| `tol_harmony` | `0.05` | Stop when relative correction is below this (weak batches stop after 1 round) |
| `tol_delta_harmony` | `0.005` | Stop when round-to-round change in relative correction is below this (0 disables) |
| `lambda_mode` | `"fixed"` | `"fixed"` uses `lamb`; `"auto"` uses dynamic `alpha * E_kb` per cluster–batch pair |
| `lamb` | `1.0` | Ridge shrinkage for cluster/batch means (`lambda_mode="fixed"`) |
| `alpha` | `0.1` | Scaling factor for `lambda_mode="auto"` |
| `batch_prune` | `0.0` | Skip cluster–batch corrections whose soft share of the batch is below this (e.g. `1e-5`) |
| `penalty` | `"classic"` | `"classic"` (`(E/O)^θ`) or `"stabilized"` (`((E+1)/(O+E+1))^θ`, bounded) |
| `init_max_cells` | `50000` | Cap cells used for k-means initialization (deterministic strided subsample); `0` = all cells |
| `max_iter_kmeans` | `4` | Inner centroid updates per outer iteration |
| `passes` | `2` | Diversity-penalty fixed-point passes |
| `target` | `"orig"` | `"orig"` (cumulative from original PCA) or `"residual"` |
| `threads` | `min(16, cpu)`; 32 if `n>=100k`, 64 if `n>=500k` | Native kernel threads; results are thread-count invariant |
| `init_mode` | `"native"` | `"native"` (deterministic xorshift k-means++) or `"sklearn"` |
| `use_native` | `True` | Use the C++ kernel when built; `False` forces pure Python |
| `seed` | `0` | Seed for k-means initialisation |
| `qc` | `True` | Attach `metadata['qc']` diagnostics (does not change the embedding) |
| `provenance` | `False` | Attach `metadata['provenance']` hashes (enable for audited runs; does not change the embedding) |

## Method

1. L2-normalise the PCA embedding; initialise `K` spherical centroids by k-means (on at most `init_max_cells` cells for large atlases).
2. Soft spherical k-means assignment with a batch-diversity penalty `(E/O)^θ` pushing per-cluster batch composition towards global proportions.
3. Cluster-specific ridge batch correction: for each cluster `k` and batch `b`, shrink the batch-mean deviation by `n_kb/(n_kb+λ)` and subtract the responsibility-weighted correction from the original PCA embedding.
4. Repeat the outer loop until the relative correction is small or its change between rounds plateaus (default cap 8; typically 3–5 rounds).

Full description, defaults rationale and optional variants: [`docs/method.md`](docs/method.md).
Benchmark tables, scaling data and determinism checks: [`docs/benchmarks.md`](docs/benchmarks.md).

### Snapshot of results (5 seeds each)

| Dataset | ARI / iLISI (v0.1.0) | Time (16 threads) |
|---|---|---:|
| PBMC 12k, 4 batches (20,729 genes, 8 labels) | 0.5424 / 0.5859 | **0.114 s** |
| Mouse spleen/lymph 30,474 cells, 4 batches (27 labels) | **0.5096** / 0.6015 | **0.289 s** |
| PBMC 40,000 cells, 8 batches (8 labels) | 0.5144 / 0.4675 | **0.329 s** |
| Weak-batch PBMC 12k, 2 batches (control) | 0.7198 / 0.7346 | **0.060 s** |

Timings above are kernel time (`qc=False, provenance=False`); the default `qc=True` adds ~10–20 ms per call for the residual-mixing diagnostics, and `provenance=True` is opt-in.

Head-to-head vs `harmonypy` 2.1.0 defaults (same PCA embeddings, same kNN + GVE-Leiden metrics, 5 seeds): ARI 0.542 vs 0.531 (PBMC 12k), 0.510 vs 0.443 (spleen 30k), 0.514 vs 0.490 (PBMC 40k), 0.720 vs 0.717 (weak-batch control). Integration time on the same server: 0.114/0.289/0.329/0.060 s vs harmonypy 0.527/1.172/0.915/0.148 s. Full tables, scale comparison, determinism checks and limits: [`docs/benchmarks.md`](docs/benchmarks.md).

## QC, provenance, multi-covariate and reference projection

```python
from mxharmonia import harmonize, harmonize_multi, fit_reference, verify

res = harmonize(z, batches, nclust=100, seed=0, provenance=True)
res.metadata["qc"]["under_corrected"]      # False -> batch mixing recovered
res.metadata["qc"]["batch_factors"][0]     # before/after same-batch fraction, recovered
assert verify(res, z, batches)["ok"]       # hashes match, embedding untampered

multi = harmonize_multi(z, {"donor": donor, "tech": tech}, vars_use=["donor", "tech"])

model = fit_reference(z_ref, batches_ref)  # reusable reference model (target='orig')
new = model.transform(z_new, batches_new)  # fast projection, no refit
model.save("ref.npz"); from mxharmonia import ReferenceModel; model = ReferenceModel.load("ref.npz")
```

- **QC** (`qc=True` by default): stop reason (`rel_corr_threshold` / `delta_plateau` / `max_iter` / `not_applicable`), `converged`, per-factor batch-mixing diagnostics on a deterministic sample of ≤512 cells (`same_batch_fraction_before/after`, `ideal_same_batch_fraction`, `recovered`, `under_corrected`), and `warnings`. `under_corrected` is raised when the input had substantial batch clustering (excess ≥ 0.03) and less than 50% of it was recovered.
- **Provenance** (`provenance=True` opt-in; default `False` to keep the default path minimal): `metadata['provenance']` = schema, package version, kernel, `input_sha256`, `embedding_sha256`, `config` + `config_sha256`, `thread_invariant=True`. `verify(result, z=None, batches=None)` recomputes and compares; to reproduce bit-for-bit, re-run with the recorded `config` and seed. Hashing is cheap at ≤100k cells and adds ~1 s at 1M cells on a 2016 server CPU.
- **Multi-covariate**: `method="sequential"` applies the single-covariate kernel variable by variable (documented approximation of joint multi-covariate Harmony; the single-variable path is unchanged bit for bit). Accepts a dict of arrays or a pandas DataFrame; AnnData: `HarmoniaBackend().run(adata, params={"vars_use": ["donor", "tech"]})`.
- **Reference projection**: `fit_reference` exports the final normalized centroids `Y (K,d)` and cluster/batch corrections `delta (B,K,d)` from the native kernel (`harmonia_run_ex`) and returns a `ReferenceModel` with `.transform()` (`harmonia_project`, openmp-parallel, deterministic per cell; numpy fallback without the native lib). Only `target='orig'` is supported; unknown batch labels are rejected.

## Determinism

- Fixed seed: repeated calls produce a bitwise-identical embedding (`max_abs_diff = 0.0`).
- Thread count 1/4/8/16/64: bitwise-identical results (block reductions use fixed cell blocks and merge order determined by `n` only, never by thread count).
- Different seeds change k-means initialisation and therefore the local optimum; results are reproducible per seed, not seed-invariant. `init_mode="sklearn"` lets you reproduce the exact Python-path centres in the native kernel.

## Repository layout

```
src/mxharmonia/
  backend.py       # harmonize(), harmonize_multi(), fit_reference(), ReferenceModel, verify(), QC & provenance
  native.py        # ctypes loader for the optional native kernel
  interfaces.py    # IntegrationOutput / IntegrationBackend
  _version.py      # package version
  csrc/harmonia_core.cpp  # C++17 + OpenMP kernel (plain C ABI)
  csrc/mxharmonia.h       # C ABI header (harmonia_run, harmonia_run_ex, harmonia_project)
  _native/         # locally built libharmonia_core.so / harmonia_core.dll (git-ignored)
scripts/           # build_harmonia_core.sh / .bat
R/                 # optional reticulate-based R wrapper (mxharmonia.R)
tests/             # pytest suite (native + Python paths)
docs/              # method.md, benchmarks.md
```

## Testing

```bash
pytest -q
```

21 tests cover input validation, determinism, thread invariance, shifted-batch reduction, AnnData adapter, pure-Python fallback, optional algorithmic controls, QC/under-correction guard, provenance/verify, multi-covariate integration, and reference-model fit/transform/save/load. With the native kernel built, native-only tests are active; otherwise they skip and the Python fallback tests still run.

## License, lineage and citation

- **License:** [Apache-2.0](LICENSE). Third-party runtime/build notes: [`THIRD-PARTY.md`](THIRD-PARTY.md).
- **Lineage:** algorithm idea follows Harmony (Korsunsky et al., *Nature Methods* 2019). This is an independent clean-room implementation with **no affiliation with or endorsement by** the original authors or project. If you use MxHarmonia in academic work, please cite the Harmony paper for the method and MxHarmonia for this implementation (see [`CITATION.cff`](CITATION.cff)).
- **Not a gated method:** MxHarmonia is not intended for clinical diagnosis without independent validation.

## Limitations

- Integrates PCA embeddings only; batch covariates beyond `batch_key` are not implemented yet.
- Defaults were selected and confirmed on the benchmarks described in `docs/benchmarks.md`; they are a reasonable general default, not a guarantee of optimality on every dataset.
- Benchmarks cover two human PBMC scRNA datasets, one mouse spleen/lymph dataset, a weak-batch control, synthetic stress tests, synthetic 100k–1M scaling, and one CosMx 6K spatial sanity check (proxy labels). Xenium/Visium labelled benchmarks are future work; biological accuracy above 100k cells has not been evaluated.
- Very large batch counts increase the per-block partial statistics memory as `O(K·B·d)` (budgeted ~192 MB); this is tested up to 100 batches (300k cells).
- All quality labels in benchmarks are dataset annotations, not re-annotated gold standards.
- Multi-covariate integration is sequential (not a joint ridge model); reference projection is a one-step application of the fitted last-round model and supports `target='orig'` only.
- QC residuals are estimated on a deterministic sample of at most 512 cells (fast, not a substitute for downstream validation).
