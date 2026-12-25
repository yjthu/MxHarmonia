"""ctypes loader for the optional C++ MxHarmonia core (own code)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

_LIB: ctypes.CDLL | None = None
_TRIED = False
_LOAD_ERROR: str | None = None


def _candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("MXHARMONIA_CORE")
    if env:
        out.append(Path(env))
    here = Path(__file__).resolve().parent
    names = ("libharmonia_core.so", "harmonia_core.dll", "libharmonia_core.dylib")
    for base in (here / "_native", here / "csrc"):
        for name in names:
            out.append(base / name)
    return out


def load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED, _LOAD_ERROR
    if _TRIED:
        return _LIB
    _TRIED = True
    last_err = None
    for path in _candidates():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            fn = lib.harmonia_run
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_uint, ctypes.c_int,
                ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ]
            fn.restype = ctypes.c_int
            if hasattr(lib, "harmonia_run_ex"):
                fn_ex = lib.harmonia_run_ex
                fn_ex.argtypes = fn.argtypes + [
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
                ]
                fn_ex.restype = ctypes.c_int
            if hasattr(lib, "harmonia_project"):
                fp = lib.harmonia_project
                fp.argtypes = [
                    ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                ]
                fp.restype = ctypes.c_int
            _LIB = lib
            return lib
        except OSError as exc:  # try next candidate
            last_err = str(exc)
    _LOAD_ERROR = last_err or "native MxHarmonia core library not found"
    return None


def native_available() -> bool:
    return load_library() is not None


def load_error() -> str | None:
    load_library()
    return _LOAD_ERROR


def run_native(
    Z: np.ndarray,
    batch_codes: np.ndarray,
    B: int,
    K: int,
    *,
    theta: float,
    lamb: float,
    sigma: float,
    max_iter_harmony: int,
    max_iter_kmeans: int,
    passes: int,
    tol_kmeans: float,
    tol_harmony: float,
    target: str,
    tol_delta_harmony: float = 0.0,
    kmeans_max_iter: int,
    init_centers: np.ndarray | None = None,
    seed: int = 0,
    threads: int = 1,
    lambda_mode: int = 0,
    alpha: float = 0.2,
    batch_prune: float = 0.0,
    penalty_mode: int = 0,
    init_max_cells: int = 0,
) -> tuple[np.ndarray, int, list[float]] | None:
    lib = load_library()
    if lib is None:
        return None
    Zc = np.ascontiguousarray(Z, dtype=np.float64)
    n, d = Zc.shape
    bc = np.ascontiguousarray(batch_codes, dtype=np.int32)
    if init_centers is not None:
        ic = np.ascontiguousarray(init_centers, dtype=np.float32)
        if ic.shape != (K, d):
            raise ValueError(f"init_centers must have shape {(K, d)}, got {ic.shape}")
        init_ptr = ic.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ic = None
        init_ptr = ctypes.POINTER(ctypes.c_float)()
    out = np.empty((n, d), dtype=np.float64)
    out_iters = ctypes.c_int(0)
    rel = np.zeros(max(1, max_iter_harmony), dtype=np.float64)
    target_mode = 1 if target == "residual" else 0
    rc = lib.harmonia_run(
        Zc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_int(d),
        bc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(B),
        ctypes.c_int(K),
        ctypes.c_double(theta),
        ctypes.c_double(lamb),
        ctypes.c_double(sigma),
        ctypes.c_int(max_iter_harmony),
        ctypes.c_int(max_iter_kmeans),
        ctypes.c_int(passes),
        ctypes.c_double(tol_kmeans),
        ctypes.c_double(tol_harmony),
        ctypes.c_double(tol_delta_harmony),
        ctypes.c_int(target_mode),
        ctypes.c_int(kmeans_max_iter),
        init_ptr,
        ctypes.c_uint(int(seed) & 0xFFFFFFFF),
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(int(lambda_mode)),
        ctypes.c_double(float(alpha)),
        ctypes.c_double(float(batch_prune)),
        ctypes.c_int(int(penalty_mode)),
        ctypes.c_int(int(init_max_cells)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_iters),
        rel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc < 0:
        raise RuntimeError(f"native harmonia core failed with code {rc}")
    iters = int(rc)
    return out, iters, [float(x) for x in rel[:iters]]


def has_reference_api() -> bool:
    """True if the loaded native library exports harmonia_run_ex / harmonia_project."""
    lib = load_library()
    return bool(lib is not None and hasattr(lib, "harmonia_run_ex") and hasattr(lib, "harmonia_project"))


def run_native_ex(
    Z: np.ndarray,
    batch_codes: np.ndarray,
    B: int,
    K: int,
    *,
    theta: float,
    lamb: float,
    sigma: float,
    max_iter_harmony: int,
    max_iter_kmeans: int,
    passes: int,
    tol_kmeans: float,
    tol_harmony: float,
    target: str,
    tol_delta_harmony: float = 0.0,
    kmeans_max_iter: int,
    init_centers: np.ndarray | None = None,
    seed: int = 0,
    threads: int = 1,
    lambda_mode: int = 0,
    alpha: float = 0.2,
    batch_prune: float = 0.0,
    penalty_mode: int = 0,
    init_max_cells: int = 0,
) -> tuple[np.ndarray, int, list[float], np.ndarray, np.ndarray] | None:
    """Like run_native, but also returns the fitted reference model (Y [K,d], delta [B,K,d])."""
    lib = load_library()
    if lib is None or not hasattr(lib, "harmonia_run_ex"):
        return None
    Zc = np.ascontiguousarray(Z, dtype=np.float64)
    n, d = Zc.shape
    bc = np.ascontiguousarray(batch_codes, dtype=np.int32)
    if init_centers is not None:
        ic = np.ascontiguousarray(init_centers, dtype=np.float32)
        if ic.shape != (K, d):
            raise ValueError(f"init_centers must have shape {(K, d)}, got {ic.shape}")
        init_ptr = ic.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ic = None
        init_ptr = ctypes.POINTER(ctypes.c_float)()
    out = np.empty((n, d), dtype=np.float64)
    out_Y = np.empty((K, d), dtype=np.float32)
    out_delta = np.empty((B, K, d), dtype=np.float64)
    out_iters = ctypes.c_int(0)
    rel = np.zeros(max(1, max_iter_harmony), dtype=np.float64)
    target_mode = 1 if target == "residual" else 0
    rc = lib.harmonia_run_ex(
        Zc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_int(d),
        bc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(B),
        ctypes.c_int(K),
        ctypes.c_double(theta),
        ctypes.c_double(lamb),
        ctypes.c_double(sigma),
        ctypes.c_int(max_iter_harmony),
        ctypes.c_int(max_iter_kmeans),
        ctypes.c_int(passes),
        ctypes.c_double(tol_kmeans),
        ctypes.c_double(tol_harmony),
        ctypes.c_double(tol_delta_harmony),
        ctypes.c_int(target_mode),
        ctypes.c_int(kmeans_max_iter),
        init_ptr,
        ctypes.c_uint(int(seed) & 0xFFFFFFFF),
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(int(lambda_mode)),
        ctypes.c_double(float(alpha)),
        ctypes.c_double(float(batch_prune)),
        ctypes.c_int(int(penalty_mode)),
        ctypes.c_int(int(init_max_cells)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_iters),
        rel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_delta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc < 0:
        raise RuntimeError(f"native harmonia core failed with code {rc}")
    iters = int(rc)
    return out, iters, [float(x) for x in rel[:iters]], out_Y, out_delta


def project_native(
    Z_new: np.ndarray,
    batch_codes: np.ndarray,
    B: int,
    Y: np.ndarray,
    K: int,
    delta: np.ndarray,
    sigma: float,
    threads: int = 1,
) -> np.ndarray | None:
    """Apply a fitted reference model (Y [K,d] float32, delta [B,K,d]) to new cells."""
    lib = load_library()
    if lib is None or not hasattr(lib, "harmonia_project"):
        return None
    Zc = np.ascontiguousarray(Z_new, dtype=np.float64)
    n, d = Zc.shape
    bc = np.ascontiguousarray(batch_codes, dtype=np.int32)
    Yc = np.ascontiguousarray(Y, dtype=np.float32)
    Dc = np.ascontiguousarray(delta, dtype=np.float64)
    if Yc.shape != (K, d):
        raise ValueError(f"Y must have shape {(K, d)}, got {Yc.shape}")
    if Dc.shape != (B, K, d):
        raise ValueError(f"delta must have shape {(B, K, d)}, got {Dc.shape}")
    out = np.empty((n, d), dtype=np.float64)
    rc = lib.harmonia_project(
        Zc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_int(d),
        bc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(B),
        Yc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(K),
        Dc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(float(sigma)),
        ctypes.c_int(max(1, int(threads))),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc < 0:
        raise RuntimeError(f"native harmonia_project failed with code {rc}")
    return out
