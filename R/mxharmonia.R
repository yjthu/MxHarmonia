# Thin R wrapper around the Python package `mxharmonia` (Apache-2.0), built on
# reticulate.  It is an optional convenience layer: the algorithm and native
# C++ kernel live in the Python package; no R compilation is needed.
#
# Usage:
#   install.packages("reticulate")
#   reticulate::use_python(Sys.getenv("MXHARMONIA_PYTHON", required = FALSE), required = TRUE)
#   source("R/mxharmonia.R")
#   res <- mxh_harmonize(pcs, batches, nclust = 100, seed = 0)
#   Z <- mxh_embedding(res)
#
# `pcs` is a numeric matrix (cells x PCs); `batches` is a vector of batch labels.

mxh_module <- function() {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required: install.packages('reticulate')")
  }
  reticulate::import("mxharmonia", delay_load = FALSE)
}

mxh_result <- function(res) {
  list(
    embedding = as.matrix(reticulate::py_to_r(res$embedding)),
    metadata = reticulate::py_to_r(res$metadata),
    py = res
  )
}

mxh_harmonize <- function(pcs, batches, ...) {
  mod <- mxh_module()
  res <- mod$harmonize(z = as.matrix(pcs), batches = as.character(batches), ...)
  mxh_result(res)
}

mxh_embedding <- function(res) {
  if (is.list(res) && !is.null(res$embedding)) return(res$embedding)
  as.matrix(reticulate::py_to_r(res$embedding))
}

mxh_harmonize_multi <- function(pcs, factors, vars_use = NULL, ...) {
  mod <- mxh_module()
  fac <- lapply(factors, function(x) as.character(x))
  res <- mod$harmonize_multi(as.matrix(pcs), fac, vars_use = vars_use, ...)
  mxh_result(res)
}

mxh_fit_reference <- function(pcs, batches, ...) {
  mod <- mxh_module()
  mod$fit_reference(as.matrix(pcs), as.character(batches), ...)
}

mxh_transform <- function(model, new_pcs, new_batches, ...) {
  mod <- mxh_module()
  res <- model$transform(as.matrix(new_pcs), as.character(new_batches), ...)
  mxh_result(res)
}

mxh_verify <- function(res, pcs = NULL, batches = NULL) {
  mod <- mxh_module()
  obj <- if (is.list(res) && !is.null(res$py)) res$py else res
  out <- mod$verify(obj,
                    z = if (is.null(pcs)) NULL else as.matrix(pcs),
                    batches = if (is.null(batches)) NULL else as.character(batches))
  reticulate::py_to_r(out)
}
