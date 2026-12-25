/* MxHarmonia C ABI (Apache-2.0).
 *
 * Link against libharmonia_core.so / harmonia_core.dll.
 * All arrays are row-major, C-contiguous.
 *
 *   Z        : (n, d) double, PCA embedding
 *   batches  : (n)    int32 codes in [0, B)
 *   out      : (n, d) double, corrected embedding (also used as workspace)
 *
 * harmonia_run     : integrate (returns outer iterations run, or <0 error)
 * harmonia_run_ex  : same, additionally returns the final reference model:
 *                    out_Y     (K, d) float  normalised cluster centroids
 *                    out_delta (B, K, d) double cluster/batch corrections
 * harmonia_project : apply a fitted reference model to new cells:
 *                    out = Z_new - sum_k R_k(Y) * delta[batch_new, k]
 */
#ifndef MXHARMONIA_H
#define MXHARMONIA_H

#ifdef __cplusplus
extern "C" {
#endif

int harmonia_run(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    int K, double theta, double lamb, double sigma,
    int max_iter_harmony, int max_iter_kmeans, int passes,
    double tol_kmeans, double tol_harmony, double tol_delta_harmony, int target_mode,
    int kmeans_max_iter, const float* init_Y, unsigned int seed, int threads,
    int lambda_mode, double alpha, double batch_prune, int penalty_mode, int init_max_cells,
    double* out, int* out_iters, double* out_rel_corr);

int harmonia_run_ex(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    int K, double theta, double lamb, double sigma,
    int max_iter_harmony, int max_iter_kmeans, int passes,
    double tol_kmeans, double tol_harmony, double tol_delta_harmony, int target_mode,
    int kmeans_max_iter, const float* init_Y, unsigned int seed, int threads,
    int lambda_mode, double alpha, double batch_prune, int penalty_mode, int init_max_cells,
    double* out, int* out_iters, double* out_rel_corr,
    float* out_Y, double* out_delta);

int harmonia_project(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    const float* Y, int K,
    const double* delta, double sigma, int threads,
    double* out);

#ifdef __cplusplus
}
#endif
#endif /* MXHARMONIA_H */
