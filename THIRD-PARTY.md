# Third-party components

MxHarmonia's own source code is licensed under Apache-2.0 (see `LICENSE`).

Runtime/build dependencies (not vendored; installed separately by the user):

| Component | Role | License |
|---|---|---|
| NumPy | array operations | BSD-3-Clause |
| scikit-learn (optional) | centroid initialisation; `init_mode="sklearn"` (`HarmoniaBackend.run` does not require it when the native kernel is used with `init_mode="native"`) | BSD-3-Clause |
| anndata + pandas (optional) | AnnData adapter only | anndata: BSD-3-Clause; pandas: BSD-3-Clause |
| pytest (optional) | test suite only | MIT |
| GCC libgomp / OpenMP runtime | built into the native kernel shared library | GPL-3.0 with the GCC Runtime Library Exception (dynamic runtime only; no GPL code in MxHarmonia sources) |
| MSVC OpenMP runtime (`vcomp140.dll`) | native kernel on Windows | Redistributable under the Microsoft Visual Studio license terms |

We do **not** depend on or redistribute `harmony` (R package) or `harmonypy` (Python port). They are separate GPL-3.0 projects. If you install `harmonypy` yourself to compare against MxHarmonia, its license applies to your use of it.

The algorithm follows the published method of Korsunsky et al., *Nature Methods* 16, 1289–1296 (2019), doi:10.1038/s41592-019-0619-0. MxHarmonia is an independent implementation and is not affiliated with or endorsed by the original authors or project.
