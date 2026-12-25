"""MxHarmonia: clean-room batch integration backend (own code, no GPL dependency).

Implements the published method idea of Korsunsky et al. (Nature Methods 2019):
soft spherical k-means clustering with a batch-diversity penalty, alternating
with a cluster-specific ridge correction of the PCA embedding.  The code is
written from the method description only; it does not import or copy
harmonypy, harmony, or any other GPL implementation.

The native C++/OpenMP kernel (``csrc/harmonia_core.cpp``) is the default
runtime path when the compiled library is present; a pure-Python fallback is
always available.

See ``docs/method.md`` and ``docs/benchmarks.md`` for method details, defaults
and benchmark results.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

import numpy as np

from . import native
from ._version import __version__
from .interfaces import IntegrationBackend, IntegrationOutput

__all__ = [
    "HarmoniaBackend",
    "IntegrationOutput",
    "ReferenceModel",
    "fit_reference",
    "harmonize",
    "harmonize_multi",
    "verify",
]

_DOC_LIMITS_NOTE = (
    "MxHarmonia integrates PCA embeddings only; it does not modify count or "
    "expression layers and is not a differential-expression method."
)


def _normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)




_PROVENANCE_SCHEMA = "mxharmonia-provenance-1"
_QC_SAMPLE_CELLS = 512
_QC_K = 15


def _default_threads(n: int) -> int:
    cpus = os.cpu_count() or 1
    if n >= 500000:
        return min(64, cpus)
    if n >= 100000:
        return min(32, cpus)
    return min(16, cpus)


def _array_sha256(a: Any) -> str:
    arr = np.ascontiguousarray(a, dtype=np.float64)
    h = hashlib.sha256()
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _knn_same_batch_fraction(X: np.ndarray, codes: np.ndarray, idx: np.ndarray, k: int = _QC_K) -> float:
    Xs = np.ascontiguousarray(X[idx], dtype=np.float64)
    m = Xs.shape[0]
    if m < 2:
        return 0.0
    sq = np.einsum("ij,ij->i", Xs, Xs)
    D = sq[:, None] + sq[None, :] - 2.0 * (Xs @ Xs.T)
    np.fill_diagonal(D, np.inf)
    kk = min(int(k), m - 1)
    nbr = np.argpartition(D, kk - 1, axis=1)[:, :kk]
    bc = codes[idx]
    return float((bc[nbr] == bc[:, None]).mean())


def _mix_stats(z: np.ndarray, emb: np.ndarray, codes: np.ndarray, B: int) -> dict[str, Any]:
    n = z.shape[0]
    m = min(int(_QC_SAMPLE_CELLS), n)
    idx = (np.arange(m, dtype=np.int64) * n) // m
    counts = np.bincount(codes, minlength=B).astype(float)
    props = counts / max(n, 1)
    ideal = float(np.sum(props * props))
    sb_before = _knn_same_batch_fraction(z, codes, idx, _QC_K)
    sb_after = _knn_same_batch_fraction(emb, codes, idx, _QC_K)
    ex_b = max(0.0, sb_before - ideal)
    ex_a = max(0.0, sb_after - ideal)
    recovered = float(1.0 - ex_a / ex_b) if ex_b > 1e-6 else None
    under = bool(ex_b >= 0.03 and (recovered is None or recovered < 0.5))
    return {
        "n_batches": int(B),
        "ideal_same_batch_fraction": round(ideal, 4),
        "same_batch_fraction_before": round(sb_before, 4),
        "same_batch_fraction_after": round(sb_after, 4),
        "batch_excess_before": round(ex_b, 4),
        "batch_excess_after": round(ex_a, 4),
        "recovered": None if recovered is None else round(recovered, 4),
        "under_corrected": under,
    }


def _compute_qc(z_input: np.ndarray, emb: np.ndarray, factor_codes: list[np.ndarray], meta: dict[str, Any]) -> dict[str, Any]:
    names = list(meta.get("variables") or ["batch"])
    factors = []
    warnings: list[str] = []
    any_under = False
    for i, codes in enumerate(factor_codes):
        B = int(np.max(codes)) + 1 if codes.size else 0
        st = _mix_stats(z_input, emb, codes, B)
        nm = names[i] if i < len(names) else f"batch{i}"
        st["name"] = str(nm)
        factors.append(st)
        if st["under_corrected"]:
            any_under = True
            warnings.append(
                f"under-corrected: residual batch clustering remains for '{nm}' "
                f"(same-batch neighbour fraction {st['same_batch_fraction_after']} vs ideal "
                f"{st['ideal_same_batch_fraction']}); consider more iterations or different parameters"
            )
    iters = meta.get("iters_run")
    maxit = meta.get("max_iter_harmony")
    hist = meta.get("history") or []
    if iters is None or maxit is None or not hist:
        stop_reason = "not_applicable"
        converged = None
    elif int(iters) < int(maxit):
        last_rel = float(hist[-1].get("rel_corr", 0.0))
        tol_h = float(meta.get("tol_harmony", 0.05))
        stop_reason = "rel_corr_threshold" if last_rel < tol_h else "delta_plateau"
        converged = True
    else:
        stop_reason = "max_iter"
        converged = False
    return {
        "converged": converged,
        "stop_reason": stop_reason,
        "iters_run": iters,
        "rel_corr_final": None if not hist else hist[-1].get("rel_corr"),
        "batch_factors": factors,
        "under_corrected": any_under,
        "warnings": warnings,
    }


def _compute_provenance(out: IntegrationOutput, z_input: np.ndarray, factor_codes: list[np.ndarray]) -> dict[str, Any]:
    meta = out.metadata
    keys = [
        "n_clusters", "theta", "lamb", "sigma", "max_iter_harmony", "max_iter_kmeans",
        "passes", "tol_kmeans", "tol_harmony", "tol_delta_harmony", "target",
        "lambda_mode", "alpha", "batch_prune", "penalty", "init_max_cells",
        "kmeans_max_iter", "init_mode", "seed", "kernel",
    ]
    config = {k: meta.get(k) for k in keys}
    config["n_cells"] = int(z_input.shape[0])
    config["n_dims"] = int(z_input.shape[1])
    config["n_batches"] = int(meta.get("n_batches", 0))
    config["batch_levels"] = meta.get("batch_levels")
    if meta.get("variables"):
        config["variables"] = list(meta["variables"])
    if meta.get("method"):
        config["method"] = meta["method"]
    return {
        "schema": _PROVENANCE_SCHEMA,
        "mxharmonia_version": __version__,
        "kernel": meta.get("kernel"),
        "input_sha256": _array_sha256(z_input),
        "embedding_sha256": _array_sha256(out.embedding),
        "config": config,
        "config_sha256": _canonical_json_sha256(config),
        "thread_invariant": True,
    }


def _finalize_output(out: IntegrationOutput, z_input: np.ndarray, factor_codes: list[np.ndarray],
                     qc: bool = True, provenance: bool = True) -> IntegrationOutput:
    meta = out.metadata
    warnings = list(meta.get("warnings", []))
    if qc:
        qc_info = _compute_qc(z_input, np.asarray(out.embedding, dtype=float), factor_codes, meta)
        meta["qc"] = qc_info
        for w in qc_info.get("warnings", []):
            if w not in warnings:
                warnings.append(w)
    if provenance:
        meta["provenance"] = _compute_provenance(out, z_input, factor_codes)
    if warnings:
        meta["warnings"] = warnings
    return out


def _init_centroids(Z: np.ndarray, K: int, seed: int, init_max_cells: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    n = Z.shape[0]
    m = n
    if init_max_cells > 0 and init_max_cells < n:
        m = int(init_max_cells)
    try:
        if m < n:
            idx = (np.arange(m, dtype=np.int64) * n) // m
            fit_Z = Z[idx]
        else:
            fit_Z = Z
        km = KMeans(n_clusters=K, n_init=1, random_state=seed, max_iter=50).fit(fit_Z)
        centers = np.asarray(km.cluster_centers_, dtype=float)
    except Exception:
        rng = np.random.default_rng(seed)
        idx = rng.choice(Z.shape[0], size=K, replace=False)
        centers = np.asarray(Z[idx], dtype=float)
    return _normalize_rows(centers)


def _diversity_penalty(
    R: np.ndarray,
    batch_mat: np.ndarray,
    theta: float,
    passes: int = 2,
    penalty_mode: int = 0,
) -> np.ndarray:
    """Push per-cluster batch composition toward global batch proportions."""
    if theta <= 0:
        return R
    props = batch_mat.mean(axis=0)
    eps = 1e-12
    for _ in range(max(1, int(passes))):
        O = batch_mat.T @ R  # B x K
        E = np.outer(props, R.sum(axis=0))  # B x K
        if penalty_mode == 0:
            F = np.power(np.maximum(E, eps) / np.maximum(O, eps), theta)
        else:
            F = np.power((E + 1.0) / (O + E + 1.0), theta)
        F = np.clip(F, 1e-8, 1e8)
        R = R * (batch_mat @ F)
        R /= np.maximum(R.sum(axis=1, keepdims=True), eps)
    return R


def harmonize(
    z: Any,
    batches: Any,
    *,
    theta: float = 2.0,
    lamb: float = 1.0,
    sigma: float = 0.1,
    nclust: int | None = None,
    max_iter_harmony: int = 8,
    max_iter_kmeans: int = 4,
    passes: int = 2,
    tol_kmeans: float = 1e-3,
    tol_harmony: float = 0.05,
    tol_delta_harmony: float = 0.005,
    target: str = "orig",
    fast_dtype: bool = True,
    threads: int | None = None,
    use_native: bool = True,
    kmeans_max_iter: int = 4,
    init_mode: str = "native",
    init_max_iter: int = 50,
    lambda_mode: str = "fixed",
    alpha: float = 0.1,
    batch_prune: float = 0.0,
    penalty: str = "classic",
    init_max_cells: int = 50000,
    seed: int = 0,
    qc: bool = True,
    provenance: bool = False,
    _model_store: dict | None = None,
) -> IntegrationOutput:
    """Integrate a PCA embedding across batches (MxHarmonia core API).

    Parameters
    ----------
    z:
        ``(n_cells, n_dims)`` PCA embedding (array-like, finite values).
    batches:
        Length-``n_cells`` batch labels (at least two distinct batches).
    theta, lamb, sigma:
        Batch-diversity penalty, ridge shrinkage and soft-clustering width.
    nclust:
        Number of soft clusters; default ``min(100, round(n / 30))``.
    max_iter_harmony, max_iter_kmeans, passes:
        Outer iterations (default 4, with early stopping on relative
        correction), inner centroid updates, diversity-penalty passes.
    tol_kmeans, tol_harmony, tol_delta_harmony:
        Early-stop tolerances: centroid shift, absolute relative correction
        (weak batch effects finish after 1 round), and change in relative
        correction between consecutive rounds (default 0.005; adaptive stop
        once the correction trajectory has plateaued; 0 disables).
    target:
        ``'orig'`` (default; correct cumulative deviation from the original
        embedding) or ``'residual'`` (correct the current embedding).
    fast_dtype:
        Use float32 in the optional pure-Python clustering stage.
    threads:
        Native kernel threads (default ``min(16, cpu_count)``; rises to 32 for
        ``n >= 100000`` and 64 for ``n >= 500000`` when more cores exist).  Results are
        independent of thread count.
    use_native:
        Use the compiled C++ kernel when available; falls back to Python.
    init_mode:
        ``'native'`` (deterministic xorshift k-means++ in C++) or ``'sklearn'``
        (scikit-learn KMeans centres passed into the native kernel).
    lambda_mode:
        ``'fixed'`` (default; fixed ridge penalty ``lamb``) or ``'auto'``
        (dynamic per-cluster-per-batch penalty ``alpha * E_kb`` with
        ``E_kb`` the expected cell count under batch/cluster independence;
        recommended ``alpha=0.1``).
    alpha:
        Scaling factor for ``lambda_mode='auto'`` (default 0.1; ignored
        when ``lambda_mode='fixed'``).
    batch_prune:
        Suppress correction for cluster-batch pairs whose soft assignment
        share of the batch is below this fraction (default 0.0 disables;
        often paired with ``lambda_mode='auto'`` and e.g. 1e-5).
    penalty:
        Diversity penalty form: ``'classic'`` (default; ``(E/O)^theta``) or
        ``'stabilized'`` (bounded, scale-invariant ``((E+1)/(O+E+1))^theta``).
    init_max_cells:
        Cap on cells used for k-means++/Lloyd initialisation (default
        50000; 0 uses all cells).  A deterministic strided subsample is used
        when ``0 < init_max_cells < n``; the main iterations always use all
        cells.
    seed:
        Seed for k-means initialisation (results are reproducible per seed,
        not seed-invariant).
    qc:
        Attach quality-control diagnostics under ``metadata['qc']``: stop
        reason, convergence flag and (on a deterministic sample) residual
        batch clustering before/after integration, with an
        ``under_corrected`` flag and warnings.  Does not change the embedding.
    provenance:
        Attach ``metadata['provenance']`` with SHA-256 of the canonical input
        and embedding arrays, a config hash and the package version; check it
        later with :func:`verify`.  Default ``False`` (hashing large arrays is
        measurable at 1M cells); enable for audited runs.  Does not change the
        embedding.

    Returns
    -------
    IntegrationOutput
        ``embedding`` is the corrected ``(n_cells, n_dims)`` float64 array;
        ``metadata`` contains backend, kernel, parameters, iteration history,
        batch levels, and provenance fields.
    """
    Z = np.asarray(z, dtype=float)
    if Z.ndim != 2:
        raise ValueError(f"z must be a 2-D array, got shape {Z.shape}")
    if not np.isfinite(Z).all():
        raise ValueError("z contains non-finite values")
    n, d = Z.shape
    if n < 4:
        raise ValueError(f"MxHarmonia requires at least 4 observations, got {n}")

    batches_arr = np.asarray(batches, dtype=object).astype(str).ravel()
    if batches_arr.shape[0] != n:
        raise ValueError(f"batches length ({batches_arr.shape[0]}) must equal number of rows in z ({n})")
    levels = sorted(set(batches_arr.tolist()))
    B = len(levels)
    if B < 2:
        raise ValueError(f"integration requires >=2 batches, found {B}")
    lut = {b: i for i, b in enumerate(levels)}
    batch_codes = np.array([lut[b] for b in batches_arr], dtype=int)
    batch_mat = np.zeros((n, B), dtype=float)
    batch_mat[np.arange(n), batch_codes] = 1.0

    theta = float(theta)
    lamb = float(lamb)
    sigma = float(sigma)
    if not (sigma > 0 and lamb > 0 and theta >= 0):
        raise ValueError(f"invalid parameters: theta={theta}, lamb={lamb}, sigma={sigma}")
    max_iter_harmony = int(max_iter_harmony)
    max_iter_kmeans = int(max_iter_kmeans)
    passes = int(passes)
    if max_iter_harmony < 1 or max_iter_kmeans < 1 or passes < 1:
        raise ValueError("max_iter_harmony, max_iter_kmeans and passes must be >= 1")
    tol_kmeans = float(tol_kmeans)
    tol_harmony = float(tol_harmony)
    tol_delta_harmony = float(tol_delta_harmony)
    if tol_delta_harmony < 0:
        raise ValueError(f"tol_delta_harmony must be >= 0, got {tol_delta_harmony}")
    target = str(target)
    if target not in ("orig", "residual"):
        raise ValueError(f"target must be 'orig' or 'residual', got {target}")
    if nclust is None:
        K = min(100, max(2, int(round(n / 30))))
    else:
        K = int(nclust)
    K = max(2, min(K, n - 1))
    if threads is None:
        threads = _default_threads(n)
    threads = max(1, int(threads))
    kmeans_max_iter = int(kmeans_max_iter)
    init_mode = str(init_mode)
    if init_mode not in ("native", "sklearn"):
        raise ValueError(f"init_mode must be 'native' or 'sklearn', got {init_mode}")
    lambda_mode = str(lambda_mode)
    if lambda_mode not in ("fixed", "auto"):
        raise ValueError(f"lambda_mode must be 'fixed' or 'auto', got {lambda_mode}")
    alpha = float(alpha)
    if lambda_mode == "auto" and not (alpha > 0):
        raise ValueError(f"alpha must be > 0 for lambda_mode='auto', got {alpha}")
    batch_prune = float(batch_prune)
    if batch_prune < 0:
        raise ValueError(f"batch_prune must be >= 0, got {batch_prune}")
    penalty = str(penalty)
    if penalty not in ("classic", "stabilized"):
        raise ValueError(f"penalty must be 'classic' or 'stabilized', got {penalty}")
    init_max_cells = int(init_max_cells)
    if init_max_cells < 0:
        raise ValueError(f"init_max_cells must be >= 0, got {init_max_cells}")
    lambda_mode_i = 1 if lambda_mode == "auto" else 0
    penalty_mode_i = 1 if penalty == "stabilized" else 0

    algorithm_reference = (
        "Korsunsky et al., Nature Methods 2019 (method idea only; independent clean-room "
        "implementation; not affiliated with or endorsed by the original project)"
    )
    implementation_license = "Apache-2.0 (clean-room implementation; no third-party code)"

    init_centers = None
    if use_native and init_mode == "sklearn":
        from sklearn.cluster import KMeans

        km = KMeans(
            n_clusters=K, n_init=1, random_state=int(seed), max_iter=int(init_max_iter)
        ).fit(_normalize_rows(Z))
        init_centers = _normalize_rows(np.asarray(km.cluster_centers_, dtype=float)).astype(np.float32)

    t0 = time.perf_counter()
    if use_native:
        model_parts = None
        _nk = dict(
            theta=theta,
            lamb=lamb,
            sigma=sigma,
            max_iter_harmony=max_iter_harmony,
            max_iter_kmeans=max_iter_kmeans,
            passes=passes,
            tol_kmeans=tol_kmeans,
            tol_harmony=tol_harmony,
            target=target,
            tol_delta_harmony=tol_delta_harmony,
            kmeans_max_iter=kmeans_max_iter,
            init_centers=init_centers,
            seed=int(seed),
            threads=threads,
            lambda_mode=lambda_mode_i,
            alpha=alpha,
            batch_prune=batch_prune,
            penalty_mode=penalty_mode_i,
            init_max_cells=init_max_cells,
        )
        if _model_store is not None and native.has_reference_api():
            res_ex = native.run_native_ex(Z, batch_codes, B, K, **_nk)
            if res_ex is not None:
                native_res = res_ex[:3]
                model_parts = res_ex[3:]
            else:
                native_res = None
        else:
            native_res = native.run_native(Z, batch_codes, B, K, **_nk)
        if native_res is not None:
            emb, iters_run, rel_list = native_res
            elapsed = time.perf_counter() - t0
            if not np.isfinite(emb).all():
                raise RuntimeError("native MxHarmonia kernel produced non-finite embeddings")
            out = IntegrationOutput(
                kind="embedding",
                embedding=emb,
                metadata={
                    "backend": "harmonia",
                    "kernel": "cpp",
                    "algorithm_reference": algorithm_reference,
                    "implementation_license": implementation_license,
                    "n_batches": B,
                    "batch_levels": [str(b) for b in levels],
                    "embedding_dim": int(d),
                    "n_clusters": int(K),
                    "theta": theta,
                    "lamb": lamb,
                    "sigma": sigma,
                    "max_iter_harmony": max_iter_harmony,
                    "max_iter_kmeans": max_iter_kmeans,
                    "passes": passes,
                    "tol_harmony": tol_harmony,
                    "tol_delta_harmony": tol_delta_harmony,
                    "target": target,
                    "fast_dtype": True,
                    "kmeans_max_iter": kmeans_max_iter,
                    "init_mode": init_mode,
                    "lambda_mode": lambda_mode,
                    "alpha": alpha,
                    "batch_prune": batch_prune,
                    "penalty": penalty,
                    "init_max_cells": init_max_cells,
                    "threads": threads,
                    "iters_run": int(iters_run),
                    "history": [{"iter": i, "rel_corr": round(v, 6)} for i, v in enumerate(rel_list)],
                    "seed": int(seed),
                    "elapsed_sec": round(float(elapsed), 3),
                },
            )
            if model_parts is not None and _model_store is not None:
                _model_store["centroids"] = np.ascontiguousarray(model_parts[0], dtype=np.float32)
                _model_store["delta"] = np.ascontiguousarray(model_parts[1], dtype=np.float64)
            return _finalize_output(out, Z, [batch_codes], qc=qc, provenance=provenance)

    t0 = time.perf_counter()
    Z_corr = Z.copy()
    Z_cos = _normalize_rows(Z_corr)
    Y = _init_centroids(Z_cos, K, seed, init_max_cells=init_max_cells)
    cdt = np.float32 if fast_dtype else np.float64
    bm = batch_mat.astype(cdt) if fast_dtype else batch_mat
    Z_cos_c = Z_cos.astype(cdt)
    Y_c = Y.astype(cdt)
    history: list[dict[str, float]] = []
    batch_n = batch_mat.sum(axis=0)  # B

    def assign(Ycur: np.ndarray) -> np.ndarray:
        dist = cdt(2.0) - cdt(2.0) * (Z_cos_c @ Ycur.T)
        logits = -dist / cdt(sigma)
        logits -= logits.max(axis=1, keepdims=True)
        R = np.exp(logits, dtype=cdt)
        R /= np.maximum(R.sum(axis=1, keepdims=True), cdt(1e-12))
        return _diversity_penalty(R, bm, theta, passes, penalty_mode_i)

    for it in range(max_iter_harmony):
        R = assign(Y_c)
        for _ in range(max_iter_kmeans):
            Y_c = _normalize_rows(R.T @ Z_cos_c).astype(cdt)
            R_new = assign(Y_c)
            delta_r = float(np.abs(R_new - R).max())
            R = R_new
            if delta_r < tol_kmeans:
                break
        Y_c = _normalize_rows(R.T @ Z_cos_c).astype(cdt)
        R64 = np.asarray(R, dtype=np.float64)

        target_mat = Z_corr if target == "residual" else Z
        counts = batch_mat.T @ R64  # B x K
        sums = np.zeros((K, B, d), dtype=float)
        for b in range(B):
            idx = batch_codes == b
            sums[:, b, :] = R64[idx].T @ target_mat[idx]
        counts_t = counts.T  # K x B
        means = sums / np.maximum(counts_t[:, :, None], 1e-12)
        n_k = counts_t.sum(axis=1, keepdims=True)
        m_k = (counts_t[:, :, None] * means).sum(axis=1) / np.maximum(n_k, 1e-12)
        if lambda_mode_i == 1:
            e_kb = n_k * (batch_n[None, :] / float(n))
            lam_eff = alpha * e_kb
        else:
            lam_eff = np.full_like(counts_t, lamb)
        shrink = counts_t / np.maximum(counts_t + lam_eff, 1e-12)
        if batch_prune > 0:
            share = counts_t / np.maximum(batch_n[None, :], 1e-12)
            shrink = np.where(share < batch_prune, 0.0, shrink)
        shrink = np.where(counts_t > 0, shrink, 0.0)
        delta = shrink[:, :, None] * (means - m_k[:, None, :])
        corr = np.zeros_like(Z_corr)
        for b in range(B):
            idx = batch_codes == b
            corr[idx] = R64[idx] @ delta[:, b, :]
        if target == "residual":
            Z_corr = Z_corr - corr
        else:
            Z_corr = Z - corr
        rel = float(np.linalg.norm(corr) / max(1e-12, np.linalg.norm(Z_corr)))
        history.append({"iter": it, "rel_corr": round(rel, 6)})
        stop = rel < tol_harmony
        if not stop and tol_delta_harmony > 0 and it >= 1:
            if abs(history[-1]["rel_corr"] - history[-2]["rel_corr"]) < tol_delta_harmony:
                stop = True
        if it + 1 >= max_iter_harmony or stop:
            break
        Z_cos_c = _normalize_rows(Z_corr).astype(cdt)

    if not np.isfinite(Z_corr).all():
        raise RuntimeError("MxHarmonia backend produced non-finite embeddings")
    elapsed = time.perf_counter() - t0
    out = IntegrationOutput(
        kind="embedding",
        embedding=Z_corr,
        metadata={
            "backend": "harmonia",
            "kernel": "python",
            "algorithm_reference": algorithm_reference,
            "implementation_license": implementation_license,
            "n_batches": B,
            "batch_levels": [str(b) for b in levels],
            "embedding_dim": int(d),
            "n_clusters": int(K),
            "theta": theta,
            "lamb": lamb,
            "sigma": sigma,
            "max_iter_harmony": max_iter_harmony,
            "max_iter_kmeans": max_iter_kmeans,
            "passes": passes,
            "tol_harmony": tol_harmony,
            "tol_delta_harmony": tol_delta_harmony,
            "target": target,
            "fast_dtype": fast_dtype,
            "kmeans_max_iter": kmeans_max_iter,
            "init_mode": "python",
            "lambda_mode": lambda_mode,
            "alpha": alpha,
            "batch_prune": batch_prune,
            "penalty": penalty,
            "init_max_cells": init_max_cells,
            "iters_run": len(history),
            "history": history,
            "seed": int(seed),
            "elapsed_sec": round(float(elapsed), 3),
            "notes": _DOC_LIMITS_NOTE,
        },
    )
    if _model_store is not None:
        _model_store["centroids"] = np.ascontiguousarray(Y_c, dtype=np.float32)
        _model_store["delta"] = np.ascontiguousarray(np.transpose(delta, (1, 0, 2)), dtype=np.float64)
    return _finalize_output(out, Z, [batch_codes], qc=qc, provenance=provenance)


def harmonize_multi(
    z: Any,
    batch_factors: Any,
    vars_use: Any = None,
    *,
    method: str = "sequential",
    seed: int = 0,
    qc: bool = True,
    provenance: bool = True,
    **kwargs: Any,
) -> IntegrationOutput:
    """Integrate across several batch covariates (e.g. donor, technology, site).

    ``batch_factors`` may be a dict of label arrays or a pandas DataFrame.
    Only ``method="sequential"`` is implemented: covariates in ``vars_use`` are
    integrated one after another, each with the single-covariate
    :func:`harmonize` kernel.  The single-covariate path is unchanged; this is
    a documented sequential approximation of joint multi-covariate Harmony.
    """
    if method != "sequential":
        raise ValueError(f"unsupported method {method!r}; only 'sequential' is implemented")
    Z = np.asarray(z, dtype=float)
    if Z.ndim != 2:
        raise ValueError(f"z must be 2-D, got {Z.shape}")
    if not np.isfinite(Z).all():
        raise ValueError("z contains non-finite values")
    n = Z.shape[0]
    if hasattr(batch_factors, "columns") and hasattr(batch_factors, "__getitem__"):
        cols = {str(c): np.asarray(batch_factors[c]).astype(str).ravel() for c in list(batch_factors.columns)}
    elif isinstance(batch_factors, dict):
        cols = {str(k): np.asarray(v).astype(str).ravel() for k, v in batch_factors.items()}
    else:
        raise TypeError("batch_factors must be a dict or a DataFrame-like object")
    if vars_use is None:
        vars_list = list(cols.keys())
    elif isinstance(vars_use, str):
        vars_list = [vars_use]
    else:
        vars_list = [str(v) for v in vars_use]
    if not vars_list:
        raise ValueError("vars_use must contain at least one variable")
    for v in vars_list:
        if v not in cols:
            raise ValueError(f"variable {v!r} not in batch_factors (have {sorted(cols)})")
        if cols[v].shape[0] != n:
            raise ValueError(f"variable {v!r} has length {cols[v].shape[0]}, expected {n}")
    if "seed" in kwargs:
        kwargs.pop("seed")
    cur = Z.copy()
    steps = []
    last_meta: dict[str, Any] = {}
    for v in vars_list:
        o = harmonize(cur, cols[v], seed=int(seed), qc=False, provenance=False, **kwargs)
        steps.append({
            "variable": v,
            "iters_run": o.metadata.get("iters_run"),
            "history": o.metadata.get("history"),
            "elapsed_sec": o.metadata.get("elapsed_sec"),
        })
        cur = o.embedding
        last_meta = o.metadata
    meta = dict(last_meta)
    meta["variables"] = vars_list
    meta["method"] = "sequential"
    meta["steps"] = steps
    meta["n_batches"] = int(len(set(cols[vars_list[-1]].tolist())))
    meta["batch_levels"] = sorted(set(cols[vars_list[-1]].tolist()))
    out = IntegrationOutput(kind="embedding", embedding=cur, metadata=meta)
    codes_list = []
    for v in vars_list:
        lv = sorted(set(cols[v].tolist()))
        lut = {b: i for i, b in enumerate(lv)}
        codes_list.append(np.array([lut[b] for b in cols[v]], dtype=np.int64))
    return _finalize_output(out, Z, codes_list, qc=qc, provenance=provenance)


def verify(result: IntegrationOutput, z: Any = None, batches: Any = None) -> dict[str, Any]:
    """Verify provenance hashes of an integration result.

    Checks embedding integrity, config hash, and (optionally) that the given
    input array and batch labels match the recorded ones.  To reproduce an
    embedding, re-run :func:`harmonize` with the parameters in
    ``result.metadata['provenance']['config']`` and the same seed: the
    embedding hash must match (results are deterministic and thread-invariant).
    """
    meta = getattr(result, "metadata", {}) or {}
    prov = meta.get("provenance")
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    if prov is None:
        checks["provenance_present"] = False
        reasons.append("result has no provenance block")
    else:
        checks["provenance_present"] = True
        emb = getattr(result, "embedding", None)
        if emb is not None:
            checks["embedding_sha256"] = (_array_sha256(emb) == prov.get("embedding_sha256"))
            if not checks["embedding_sha256"]:
                reasons.append("embedding hash mismatch (embedding modified?)")
        cfg = prov.get("config")
        checks["config_sha256"] = bool(cfg is not None and _canonical_json_sha256(cfg) == prov.get("config_sha256"))
        if not checks["config_sha256"]:
            reasons.append("config hash mismatch")
        if z is not None:
            Z = np.ascontiguousarray(np.asarray(z, dtype=float))
            checks["input_sha256"] = (_array_sha256(Z) == prov.get("input_sha256"))
            if not checks["input_sha256"]:
                reasons.append("input hash mismatch")
        if batches is not None:
            arr = np.asarray(batches, dtype=str).ravel()
            levels = meta.get("batch_levels")
            ok = (
                levels is not None
                and set(arr.tolist()).issubset({str(x) for x in levels})
                and arr.shape[0] == int(meta.get("n_cells", prov.get("config", {}).get("n_cells", arr.shape[0])))
            )
            checks["batch_labels"] = bool(ok)
            if not ok:
                reasons.append("batch labels do not match the recorded integration")
    return {"ok": bool(all(checks.values())) if checks else False, "checks": checks, "reasons": reasons}


class ReferenceModel:
    """Fitted reference model (cluster centroids + cluster/batch corrections).

    Produced by :func:`fit_reference`.  :meth:`transform` projects new cells
    into the reference embedding without re-running the reference integration.
    """

    def __init__(self, *, centroids: np.ndarray, delta: np.ndarray, metadata: dict[str, Any],
                 batch_levels: list[str], sigma: float, dim: int, n_reference: int,
                 embedding: np.ndarray | None = None) -> None:
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self.delta = np.ascontiguousarray(delta, dtype=np.float64)
        self.metadata = metadata
        self.batch_levels = [str(b) for b in batch_levels]
        self.sigma = float(sigma)
        self.dim = int(dim)
        self.n_reference = int(n_reference)
        self.embedding = embedding
        self._lut = {b: i for i, b in enumerate(self.batch_levels)}

    def transform(self, z_new: Any, batches_new: Any, *, qc: bool = False,
                  provenance: bool = False, threads: int | None = None) -> IntegrationOutput:
        Z = np.asarray(z_new, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != self.dim:
            raise ValueError(f"z_new must have shape (n, {self.dim}), got {Z.shape}")
        if not np.isfinite(Z).all():
            raise ValueError("z_new contains non-finite values")
        n = Z.shape[0]
        arr = np.asarray(batches_new, dtype=str).ravel()
        if arr.shape[0] != n:
            raise ValueError(f"batches_new length {arr.shape[0]} != {n}")
        unknown = sorted(set(arr.tolist()) - set(self._lut))
        if unknown:
            raise ValueError(f"batches_new contains labels not seen in the reference: {unknown[:5]}")
        codes = np.array([self._lut[b] for b in arr], dtype=np.int32)
        B = len(self.batch_levels)
        K = int(self.centroids.shape[0])
        th = int(_default_threads(n) if threads is None else threads)
        emb = None
        if native.has_reference_api():
            emb = native.project_native(Z, codes, B, self.centroids, K, self.delta, self.sigma, th)
        if emb is None:
            Zn = _normalize_rows(Z)
            dots = Zn @ np.asarray(self.centroids, dtype=float).T
            logits = -(2.0 - 2.0 * dots) / self.sigma
            logits -= logits.max(axis=1, keepdims=True)
            R = np.exp(logits)
            R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)
            corr = np.zeros_like(Z)
            for b in range(B):
                idx = codes == b
                if idx.any():
                    corr[idx] = R[idx] @ self.delta[b]
            emb = Z - corr
        meta = {
            "backend": "harmonia",
            "kernel": "reference_projection",
            "n_cells": int(n),
            "embedding_dim": self.dim,
            "n_clusters": K,
            "n_batches": B,
            "batch_levels": list(self.batch_levels),
            "sigma": self.sigma,
            "threads": th,
            "reference": {
                "n_reference": self.n_reference,
                "n_clusters": K,
                "sigma": self.sigma,
                "batch_levels": list(self.batch_levels),
            },
            "notes": _DOC_LIMITS_NOTE,
        }
        out = IntegrationOutput(kind="embedding", embedding=emb, metadata=meta)
        return _finalize_output(out, Z, [codes.astype(np.int64)], qc=qc, provenance=provenance)

    def save(self, path: Any) -> None:
        info = {
            "metadata": self.metadata,
            "batch_levels": self.batch_levels,
            "sigma": self.sigma,
            "dim": self.dim,
            "n_reference": self.n_reference,
        }
        np.savez_compressed(path, centroids=self.centroids, delta=self.delta,
                            info=np.array([json.dumps(info, default=str)]))

    @classmethod
    def load(cls, path: Any) -> "ReferenceModel":
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"][0]))
        return cls(centroids=z["centroids"], delta=z["delta"], metadata=info.get("metadata", {}),
                   batch_levels=info["batch_levels"], sigma=info["sigma"], dim=info["dim"],
                   n_reference=info["n_reference"])


def fit_reference(z: Any, batches: Any, *, seed: int = 0, qc: bool = True,
                  provenance: bool = False, **kwargs: Any) -> ReferenceModel:
    """Fit an integration and return a reusable :class:`ReferenceModel`.

    The returned model contains the fitted cluster centroids and cluster/batch
    corrections, the reference embedding and metadata; pass new cells of the
    same feature space and batch labels to :meth:`ReferenceModel.transform`.
    Only ``target='orig'`` is supported.
    """
    if str(kwargs.get("target", "orig")) != "orig":
        raise ValueError("fit_reference supports target='orig' only")
    store: dict[str, Any] = {}
    out = harmonize(z, batches, seed=int(seed), qc=qc, provenance=provenance, _model_store=store, **kwargs)
    if "centroids" not in store or "delta" not in store:
        raise RuntimeError("reference model export is unavailable for this kernel build; rebuild the native core")
    return ReferenceModel(
        centroids=store["centroids"],
        delta=store["delta"],
        metadata=out.metadata,
        embedding=out.embedding,
        batch_levels=out.metadata["batch_levels"],
        sigma=float(out.metadata["sigma"]),
        dim=int(out.metadata["embedding_dim"]),
        n_reference=int(out.embedding.shape[0]),
    )


class HarmoniaBackend(IntegrationBackend):
    """AnnData adapter for :func:`harmonize` (reads ``obsm['X_pca']``).

    ``run`` expects ``adata.obsm['X_pca']`` and a batch column in ``adata.obs``;
    it returns an :class:`IntegrationOutput` and does not mutate ``adata``.
    """

    name = "harmonia"
    output_kind = "embedding"
    implementation_license = "Apache-2.0 (clean-room implementation; no third-party code)"
    algorithm_reference = (
        "Korsunsky et al., Nature Methods 2019 (method idea only; independent clean-room "
        "implementation; not affiliated with or endorsed by the original project)"
    )

    def run(
        self,
        adata: Any,
        batch_key: str = "batch",
        params: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> IntegrationOutput:
        params = dict(params or {})
        if "X_pca" not in adata.obsm:
            raise ValueError("MxHarmonia backend requires obsm['X_pca']")
        z = np.asarray(adata.obsm["X_pca"], dtype=float)
        if z.ndim != 2 or z.shape[0] != adata.n_obs:
            raise ValueError(f"obsm['X_pca'] has invalid shape {z.shape} for {adata.n_obs} observations")
        vars_use = params.pop("vars_use", None)
        if vars_use is None and isinstance(batch_key, (list, tuple)):
            vars_use = list(batch_key)
            batch_key = None
        allowed = {
            "theta",
            "lamb",
            "sigma",
            "nclust",
            "max_iter_harmony",
            "max_iter_kmeans",
            "passes",
            "tol_kmeans",
            "tol_harmony",
            "tol_delta_harmony",
            "target",
            "fast_dtype",
            "threads",
            "use_native",
            "kmeans_max_iter",
            "init_mode",
            "init_max_iter",
            "lambda_mode",
            "alpha",
            "batch_prune",
            "penalty",
            "init_max_cells",
            "qc",
            "provenance",
        }
        kwargs = {k: v for k, v in params.items() if k in allowed}
        if vars_use is not None:
            vars_list = [str(v) for v in vars_use]
            for v in vars_list:
                if v not in adata.obs.columns:
                    raise ValueError(f"variable {v!r} not in obs")
            factors = {v: adata.obs[v].astype(str).to_numpy() for v in vars_list}
            return harmonize_multi(z, factors, vars_use=vars_list, seed=int(seed), **kwargs)
        if batch_key not in adata.obs.columns:
            raise ValueError(f"batch_key '{batch_key}' not in obs")
        batches = adata.obs[batch_key].astype(str).to_numpy()
        return harmonize(z, batches, seed=int(seed), **kwargs)

    def fit_reference(self, adata: Any, batch_key: str = "batch",
                      params: dict[str, Any] | None = None, seed: int = 0) -> ReferenceModel:
        params = dict(params or {})
        if "X_pca" not in adata.obsm:
            raise ValueError("MxHarmonia backend requires obsm['X_pca']")
        if batch_key not in adata.obs.columns:
            raise ValueError(f"batch_key '{batch_key}' not in obs")
        z = np.asarray(adata.obsm["X_pca"], dtype=float)
        if z.ndim != 2 or z.shape[0] != adata.n_obs:
            raise ValueError(f"obsm['X_pca'] has invalid shape {z.shape} for {adata.n_obs} observations")
        batches = adata.obs[batch_key].astype(str).to_numpy()
        allowed = {
            "theta", "lamb", "sigma", "nclust", "max_iter_harmony", "max_iter_kmeans",
            "passes", "tol_kmeans", "tol_harmony", "tol_delta_harmony", "fast_dtype",
            "threads", "use_native", "kmeans_max_iter", "init_mode", "init_max_iter",
            "lambda_mode", "alpha", "batch_prune", "penalty", "init_max_cells",
            "qc", "provenance",
        }
        kwargs = {k: v for k, v in params.items() if k in allowed}
        return fit_reference(z, batches, seed=int(seed), **kwargs)
