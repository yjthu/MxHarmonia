"""Tests for QC/guard, provenance/verify, multi-covariate integration and reference projection."""

from __future__ import annotations

import numpy as np
import pytest

from mxharmonia import ReferenceModel, fit_reference, harmonize, harmonize_multi, verify


def _make_embedding(n_per_type=40, n_batches=3, n_types=3, d=10, seed=0, shift=3.0):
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


def _same_batch_fraction(x, batches, k=10):
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nbr = np.argsort(d2, axis=1)[:, :k]
    return float((batches[nbr] == batches[:, None]).mean())


def test_qc_provenance_and_verify():
    z, batches, _ = _make_embedding()
    r = harmonize(z, batches, nclust=6, seed=0, provenance=True)
    assert "qc" in r.metadata and "provenance" in r.metadata
    qc = r.metadata["qc"]
    for key in ("converged", "stop_reason", "iters_run", "under_corrected", "batch_factors", "warnings"):
        assert key in qc
    f = qc["batch_factors"][0]
    assert f["name"] == "batch"
    assert f["same_batch_fraction_after"] < f["same_batch_fraction_before"]
    prov = r.metadata["provenance"]
    assert prov["schema"] == "mxharmonia-provenance-1"
    assert len(prov["input_sha256"]) == 64 and len(prov["embedding_sha256"]) == 64
    v = verify(r, z, batches)
    assert v["ok"] is True and v["checks"]["embedding_sha256"] and v["checks"]["input_sha256"]
    # tampering with the embedding breaks verification
    bad = harmonize(z, batches, nclust=6, seed=0, provenance=True)
    bad.embedding[0, 0] += 1e-6
    assert verify(bad, z, batches)["ok"] is False
    # deterministic + thread-invariant hash
    r1 = harmonize(z, batches, nclust=6, seed=0, threads=1, provenance=True)
    r4 = harmonize(z, batches, nclust=6, seed=0, threads=4, provenance=True)
    assert r1.metadata["provenance"]["embedding_sha256"] == r4.metadata["provenance"]["embedding_sha256"]
    assert r1.metadata["provenance"]["config_sha256"] == r4.metadata["provenance"]["config_sha256"]


def test_qc_can_be_disabled():
    z, batches, _ = _make_embedding()
    r = harmonize(z, batches, nclust=6, seed=0, qc=False, provenance=False)
    assert "qc" not in r.metadata and "provenance" not in r.metadata
    assert verify(r)["ok"] is False


def test_qc_flags_under_correction():
    z, batches, _ = _make_embedding(shift=5.0, seed=3)
    r = harmonize(z, batches, nclust=6, seed=0, max_iter_harmony=1, tol_harmony=0.0, tol_delta_harmony=0.0)
    qc = r.metadata["qc"]
    assert qc["stop_reason"] == "max_iter"
    assert qc["converged"] is False
    assert qc["under_corrected"] is True
    assert any("under-corrected" in w for w in r.metadata.get("warnings", []))


def test_multi_covariate_sequential():
    rng = np.random.default_rng(5)
    n_per = 30
    n = n_per * 9
    z = rng.normal(size=(n, 8))
    donor = np.array([f"D{i % 3}" for i in range(n)])
    tech = np.array([f"T{i % 2}" for i in range(n)])
    for v, shift in ((donor, 2.0), (tech, 1.5)):
        for lab in sorted(set(v.tolist())):
            z[v == lab] += rng.normal(0.0, shift, size=8)
    out = harmonize_multi(z, {"donor": donor, "tech": tech}, vars_use=["donor", "tech"], nclust=6, seed=0, provenance=True)
    assert out.embedding.shape == z.shape
    m = out.metadata
    assert m["variables"] == ["donor", "tech"]
    assert m["method"] == "sequential"
    assert len(m["steps"]) == 2
    factors = {f["name"]: f for f in m["qc"]["batch_factors"]}
    assert set(factors) == {"donor", "tech"}
    for name in ("donor", "tech"):
        assert factors[name]["same_batch_fraction_after"] < factors[name]["same_batch_fraction_before"]
    assert verify(out, z)["ok"] is True

    # DataFrame + default vars_use
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"donor": donor, "tech": tech})
    out2 = harmonize_multi(z, df, nclust=6, seed=0)
    assert out2.metadata["variables"] == ["donor", "tech"]
    with pytest.raises(ValueError, match="not in batch_factors"):
        harmonize_multi(z, {"donor": donor}, vars_use=["missing"])
    with pytest.raises(ValueError, match="unsupported method"):
        harmonize_multi(z, {"donor": donor}, method="joint")


def test_adata_vars_use():
    pd = pytest.importorskip("pandas")
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(6)
    n = 180
    z = rng.normal(size=(n, 6))
    donor = np.array([f"D{i % 3}" for i in range(n)])
    tech = np.array([f"T{i % 2}" for i in range(n)])
    adata = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame({"donor": donor, "tech": tech, "batch": tech}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_pca": z},
    )
    from mxharmonia import HarmoniaBackend

    out = HarmoniaBackend().run(adata, params={"vars_use": ["donor", "tech"], "nclust": 5}, seed=0)
    assert out.metadata["variables"] == ["donor", "tech"]
    out2 = HarmoniaBackend().run(adata, batch_key=["donor", "tech"], params={"nclust": 5}, seed=0)
    assert out2.metadata["variables"] == ["donor", "tech"]


def test_reference_model_fit_transform_save_load(tmp_path):
    z, batches, _ = _make_embedding(shift=2.5, seed=1)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(batches))
    n_train = int(0.8 * len(batches))
    tr_idx, te_idx = order[:n_train], order[n_train:]
    z_train, b_train = z[tr_idx], batches[tr_idx]
    z_new, b_new = z[te_idx], batches[te_idx]

    model = fit_reference(z_train, b_train, nclust=6, seed=0, provenance=True)
    assert model.centroids.shape == (6, z_train.shape[1])
    assert model.delta.shape == (3, 6, z_train.shape[1])
    assert model.n_reference == z_train.shape[0]
    assert model.embedding.shape == z_train.shape
    assert "provenance" in model.metadata

    # held-out cells from the same generative batches, projected without refit
    tr = model.transform(z_new, b_new, qc=True, provenance=True)
    assert tr.embedding.shape == z_new.shape
    assert tr.metadata["kernel"] == "reference_projection"
    assert _same_batch_fraction(tr.embedding, b_new) < _same_batch_fraction(z_new, b_new)
    assert verify(tr, z_new)["ok"] is True

    tr_plain = model.transform(z_new, b_new)
    assert "qc" not in tr_plain.metadata and "provenance" not in tr_plain.metadata

    # round-trip persistence
    path = tmp_path / "ref_model.npz"
    model.save(path)
    loaded = ReferenceModel.load(path)
    assert np.array_equal(loaded.centroids, model.centroids)
    assert np.array_equal(loaded.delta, model.delta)
    assert np.array_equal(loaded.transform(z_new, b_new).embedding, tr_plain.embedding)

    with pytest.raises(ValueError, match="not seen in the reference"):
        model.transform(z_new, np.array(["B9"] * len(b_new)))
    with pytest.raises(ValueError, match="target='orig'"):
        fit_reference(z_train, b_train, nclust=6, seed=0, target="residual")
