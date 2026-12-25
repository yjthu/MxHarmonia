# R wrapper

`R/mxharmonia.R` is an optional thin wrapper on top of the Python package using
[`reticulate`](https://rstudio.github.io/reticulate/).  No R compilation is
required; the C++ kernel is the one built for the Python package.

```r
# one-time: point reticulate at a Python with mxharmonia installed
Sys.setenv(RETICULATE_PYTHON = "/path/to/python")   # or use reticulate::use_python()
# if mxharmonia is not installed in that Python, add its src dir:/n# Sys.setenv(PYTHONPATH = "/path/to/MxHarmonia/src")
source("R/mxharmonia.R")

res <- mxh_harmonize(pcs, batches, nclust = 100, seed = 0)
Z <- mxh_embedding(res)
str(res$metadata$qc)          # convergence guard / residual batch mixing
mxh_verify(res, pcs, batches) # provenance hash verification

# multi-covariate (sequential over the listed variables)
res2 <- mxh_harmonize_multi(pcs, list(donor = donor, tech = tech))
# reference model: project new cells without refitting
model <- mxh_fit_reference(pcs, batches)
new_res <- mxh_transform(model, pcs_new, batches_new)
```

For a compiled R-native binding, call the C ABI directly (`src/mxharmonia/csrc/mxharmonia.h`).
