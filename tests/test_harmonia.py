"""Tests for the MxHarmonia integration backend and native kernel."""

from __future__ import annotations

import numpy as np
import pytest

from mxharmonia import HarmoniaBackend, IntegrationOutput, harmonize
from mxharmonia import native as native_core


def make_embedding(n_per_type: int = 40, n_batches: int = 2, n_types: int = 3, d: int = 10, seed: int = 0, shift: float = 3.0):
    """Build a synthetic PCA embedding with cell-type clusters and a batch shift."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.0, size=(n_types, d))
    zs, batches, labels = [], [], []
    for b in range(n_batches):
        for t in range(n_types):
            z = centers[t] + rng.normal(0.0, 0.5, size=(n_per_type, d))
            if b > 0:
                z = z + rng.normal(0.0, shift, size=(1, d))
            zs.append(z)
            batches.extend([f"B{b + 1}"] * n_per_type)
            labels.extend([t] * n_per_type)
    return np.vstack(zs), np.array(batches), np.array(labels)


def _make_adata(z, batches):
    pd = pytest.importorskip("pandas")
    ad = pytest.importorskip("anndata")
    return ad.AnnData(
        X=np.zeros((z.shape[0], 1), dtype=np.float32),
        obs=pd.DataFrame({"batch": batches}, index=[f"c{i}" for i in range(z.shape[0])]),
        obsm={"X_pca": z},
    )


def test_harmonize_output_metadata_and_shape():
    z, batches, _ = make_embedding()
    res = harmonize(z, batches, nclust=4, seed=0)
    assert isinstance(res, IntegrationOutput)
    assert res.kind == "embedding"
    assert res.embedding.shape == z.shape
    assert np.isfinite(res.embedding).all()
    meta = res.metadata
    assert meta["backend"] == "harmonia"
    assert meta["n_batches"] == 2
    assert meta["embedding_dim"] == z.shape[1]
    assert meta["n_clusters"] == 4
    assert meta["theta"] == 2.0 and meta["lamb"] == 1.0 and meta["sigma"] == 0.1
    assert meta["iters_run"] in (1, 2, 3, 4, 5, 6, 7, 8)
    assert meta["max_iter_harmony"] == 8
    assert meta["tol_delta_harmony"] == 0.005
    assert meta["lambda_mode"] == "fixed"
    assert meta["alpha"] == 0.1
    assert meta["batch_prune"] == 0.0
    assert meta["penalty"] == "classic"
    assert meta["init_max_cells"] == 50000
    assert "clean-room" in meta["implementation_license"]
    assert "Korsunsky" in meta["algorithm_reference"]
    expected_kernel = "cpp" if native_core.native_available() else "python"
    assert meta["kernel"] == expected_kernel


def test_harmonize_is_deterministic_for_fixed_seed():
    z, batches, _ = make_embedding(seed=3)
    first = harmonize(z, batches, nclust=5, seed=7).embedding
    second = harmonize(z, batches, nclust=5, seed=7).embedding
    assert np.array_equal(first, second)


def test_harmonize_reduces_batch_shift():
    z, batches, _ = make_embedding(seed=1, shift=3.0)
    b1, b2 = batches == "B1", batches == "B2"
    raw_gap = float(np.linalg.norm(z[b1].mean(0) - z[b2].mean(0)))
    emb = harmonize(z, batches, nclust=4, seed=0).embedding
    new_gap = float(np.linalg.norm(emb[b1].mean(0) - emb[b2].mean(0)))
    assert new_gap < raw_gap * 0.8


def test_harmonize_input_validation():
    z, batches, _ = make_embedding()
    with pytest.raises(ValueError, match="at least 4"):
        harmonize(z[:3], batches[:3])
    with pytest.raises(ValueError, match="non-finite"):
        bad = z.copy()
        bad[0, 0] = np.nan
        harmonize(bad, batches)
    with pytest.raises(ValueError, match="2 batches"):
        harmonize(z, np.array(["only-one"] * len(batches)))
    with pytest.raises(ValueError, match="batches length"):
        harmonize(z, batches[:-1])
    with pytest.raises(ValueError, match="invalid parameters"):
        harmonize(z, batches, sigma=0.0)
    with pytest.raises(ValueError, match="invalid parameters"):
        harmonize(z, batches, lamb=-1.0)
    with pytest.raises(ValueError, match="target"):
        harmonize(z, batches, target="other")
    with pytest.raises(ValueError, match="init_mode"):
        harmonize(z, batches, init_mode="other")
    with pytest.raises(ValueError, match=">= 1"):
        harmonize(z, batches, max_iter_harmony=0)


def test_small_dataset_is_supported():
    z, batches, _ = make_embedding(n_per_type=2, n_types=2, seed=0)
    res = harmonize(z, batches, nclust=50, seed=0)
    assert res.embedding.shape == z.shape
    assert np.isfinite(res.embedding).all()
    assert res.metadata["n_clusters"] <= z.shape[0] - 1


def test_python_fallback_path():
    z, batches, _ = make_embedding(seed=2)
    res = harmonize(z, batches, nclust=4, seed=0, use_native=False)
    assert res.metadata["kernel"] == "python"
    assert res.metadata["backend"] == "harmonia"
    assert np.isfinite(res.embedding).all()
    again = harmonize(z, batches, nclust=4, seed=0, use_native=False)
    assert np.array_equal(res.embedding, again.embedding)


def test_backend_anndata_api():
    pytest.importorskip("pandas")
    ad = pytest.importorskip("anndata")
    z, batches, _ = make_embedding(seed=4)
    adata = _make_adata(z, batches)
    before = adata.obsm["X_pca"].copy()
    out = HarmoniaBackend().run(adata, batch_key="batch", params={"nclust": 5, "max_iter_harmony": 2}, seed=0)
    assert out.embedding.shape == z.shape
    assert out.metadata["n_clusters"] == 5
    assert np.array_equal(adata.obsm["X_pca"], before)  # input not mutated
    with pytest.raises(ValueError, match="nope"):
        HarmoniaBackend().run(adata, batch_key="nope", params={})
    del adata.obsm["X_pca"]
    with pytest.raises(ValueError, match="X_pca"):
        HarmoniaBackend().run(adata, batch_key="batch", params={})


def test_native_kernel_thread_invariance():
    if not native_core.native_available():
        pytest.skip("native MxHarmonia core library not built for this platform")
    z, batches, _ = make_embedding(seed=5, n_per_type=60)
    one = harmonize(z, batches, nclust=8, seed=0, threads=1)
    four = harmonize(z, batches, nclust=8, seed=0, threads=4)
    assert one.metadata["kernel"] == "cpp" and four.metadata["kernel"] == "cpp"
    assert np.array_equal(one.embedding, four.embedding)
    again = harmonize(z, batches, nclust=8, seed=0, threads=4)
    assert np.array_equal(four.embedding, again.embedding)


def test_native_kernel_sklearn_init():
    if not native_core.native_available():
        pytest.skip("native MxHarmonia core library not built for this platform")
    z, batches, _ = make_embedding(seed=6)
    res = harmonize(z, batches, nclust=5, init_mode="sklearn", seed=0)
    assert res.metadata["kernel"] == "cpp"
    assert res.metadata["init_mode"] == "sklearn"
    assert np.isfinite(res.embedding).all()


def test_seed_changes_result():
    z, batches, _ = make_embedding(seed=7)
    a = harmonize(z, batches, nclust=5, seed=0).embedding
    b = harmonize(z, batches, nclust=5, seed=1).embedding
    assert not np.array_equal(a, b)


def test_auto_lambda_pruning_stabilized_penalty():
    z, batches, _ = make_embedding(seed=8, n_per_type=60)
    kw = dict(
        nclust=6,
        seed=0,
        lambda_mode="auto",
        alpha=0.2,
        batch_prune=1e-5,
        penalty="stabilized",
    )
    r1 = harmonize(z, batches, **kw)
    r2 = harmonize(z, batches, **kw)
    assert np.array_equal(r1.embedding, r2.embedding)
    m = r1.metadata
    assert m["lambda_mode"] == "auto"
    assert m["alpha"] == 0.2
    assert m["batch_prune"] == 1e-5
    assert m["penalty"] == "stabilized"
    assert np.isfinite(r1.embedding).all()
    b1, b2 = batches == "B1", batches == "B2"
    raw_gap = float(np.linalg.norm(z[b1].mean(0) - z[b2].mean(0)))
    new_gap = float(np.linalg.norm(r1.embedding[b1].mean(0) - r1.embedding[b2].mean(0)))
    assert new_gap < raw_gap * 0.9


def test_new_options_on_python_fallback():
    pytest.importorskip("sklearn")
    z, batches, _ = make_embedding(seed=9)
    kw = dict(
        nclust=5,
        seed=0,
        use_native=False,
        lambda_mode="auto",
        alpha=0.2,
        batch_prune=1e-5,
        penalty="stabilized",
        init_max_cells=60,
    )
    r1 = harmonize(z, batches, **kw)
    r2 = harmonize(z, batches, **kw)
    assert r1.metadata["kernel"] == "python"
    assert r1.metadata["lambda_mode"] == "auto"
    assert r1.metadata["penalty"] == "stabilized"
    assert np.array_equal(r1.embedding, r2.embedding)
    assert np.isfinite(r1.embedding).all()


def test_init_max_cells_subsamples_deterministically():
    z, batches, _ = make_embedding(seed=10, n_per_type=80)
    r1 = harmonize(z, batches, nclust=5, seed=0, init_max_cells=40)
    r2 = harmonize(z, batches, nclust=5, seed=0, init_max_cells=40)
    assert np.array_equal(r1.embedding, r2.embedding)
    assert r1.metadata["init_max_cells"] == 40


def test_new_options_validation():
    z, batches, _ = make_embedding(seed=11)
    with pytest.raises(ValueError, match="lambda_mode"):
        harmonize(z, batches, lambda_mode="other")
    with pytest.raises(ValueError, match="alpha"):
        harmonize(z, batches, lambda_mode="auto", alpha=0.0)
    with pytest.raises(ValueError, match="penalty"):
        harmonize(z, batches, penalty="other")
    with pytest.raises(ValueError, match="batch_prune"):
        harmonize(z, batches, batch_prune=-0.1)
    with pytest.raises(ValueError, match="init_max_cells"):
        harmonize(z, batches, init_max_cells=-1)


def test_new_options_native_thread_invariance():
    if not native_core.native_available():
        pytest.skip("native MxHarmonia core library not built for this platform")
    z, batches, _ = make_embedding(seed=12, n_per_type=80)
    kw = dict(nclust=8, seed=0, lambda_mode="auto", alpha=0.2, batch_prune=1e-5, penalty="stabilized")
    one = harmonize(z, batches, threads=1, **kw)
    four = harmonize(z, batches, threads=4, **kw)
    assert one.metadata["kernel"] == "cpp"
    assert np.array_equal(one.embedding, four.embedding)
