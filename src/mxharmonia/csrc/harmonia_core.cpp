// MxHarmonia: clean-room batch integration core (Apache-2.0).
// Implements soft spherical k-means with batch-diversity penalty and
// cluster-specific ridge batch correction. No third-party GPL code.
// Algorithm idea follows Harmony (Korsunsky et al., Nature Methods 2019);
// this is an independent implementation, not affiliated with or endorsed
// by the original authors or project.
//
// Optional improvements (off by default unless selected by the caller):
//   - dynamic per-cluster-per-batch ridge penalty (lambda = alpha * expected cells)
//   - batch pruning of negligible cluster-batch pairs
//   - stabilized (bounded, scale-invariant) diversity penalty
//   - deterministic blocked reductions and subsampled initialization for large atlases
//
// Compiled as a plain C ABI shared library and called via ctypes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint32_t seed) {
        s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)seed;
        next();
        next();
    }
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    // uniform in [0,1) with 24-bit precision, deterministic across platforms
    float uniform() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
};

static inline float l2_normalize_row(float* row, int d) {
    float s = 0.0f;
    for (int j = 0; j < d; ++j) s += row[j] * row[j];
    float nrm = std::sqrt(s);
    if (nrm < 1e-12f) return 0.0f;
    float inv = 1.0f / nrm;
    for (int j = 0; j < d; ++j) row[j] *= inv;
    return nrm;
}

#if defined(__AVX2__)
// Deterministic vectorised expf for the softmax (degree-6 Taylor on
// [-ln2/2, ln2/2] after range reduction).  Max relative error ~1e-7.
static inline __m256 mxh_exp_ps(__m256 x) {
    const __m256 vlog2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 vln2hi = _mm256_set1_ps(0.693359375f);
    const __m256 vln2lo = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 t = _mm256_mul_ps(x, vlog2e);
    const __m256 kf = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ki = _mm256_cvttps_epi32(kf);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(kf, vln2hi));
    r = _mm256_sub_ps(r, _mm256_mul_ps(kf, vln2lo));
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 scale = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, scale);
}
#endif

}  // namespace

#ifdef _WIN32
#define MXSCOPE_EXPORT __declspec(dllexport)
#else
#define MXSCOPE_EXPORT
#endif

extern "C" {

// Return value: number of harmony iterations run (>=1), or negative error code:
// -1 invalid args, -2 non-finite result.
//
// lambda_mode: 0 = fixed penalty (lamb), 1 = dynamic penalty alpha * E_kb
// penalty_mode: 0 = classic (E/O)^theta, 1 = stabilized ((E+1)/(O+E+1))^theta
// batch_prune: suppress corrections for cluster-batch pairs with soft share < batch_prune (0 disables)
// init_max_cells: cap on cells used for k-means initialization (<=0 or >=n means use all cells)
static int harmonia_run_impl(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    int K, double theta, double lamb, double sigma,
    int max_iter_harmony, int max_iter_kmeans, int passes,
    double tol_kmeans, double tol_harmony, double tol_delta_harmony, int target_mode,  // 0=orig, 1=residual
    int kmeans_max_iter, const float* init_Y, unsigned int seed, int threads,
    int lambda_mode, double alpha, double batch_prune, int penalty_mode, int init_max_cells,
    double* out, int* out_iters, double* out_rel_corr,
    float* out_Y, double* out_delta) {
    if (!Z || !batch_codes || !out || n < 4 || d < 1 || B < 2 || K < 2 ||
        sigma <= 0.0 || theta < 0.0 ||
        max_iter_harmony < 1 || max_iter_kmeans < 1 || passes < 1) {
        return -1;
    }
    if (lambda_mode != 0 && lambda_mode != 1) return -1;
    if (lambda_mode == 0 && lamb <= 0.0) return -1;
    if (lambda_mode == 1 && !(alpha > 0.0)) return -1;
    if (penalty_mode != 0 && penalty_mode != 1) return -1;
    if (batch_prune < 0.0) return -1;
    if (init_max_cells < 0) return -1;
    if (tol_delta_harmony < 0.0) return -1;

    if (K > n) K = n;
    int nthreads = threads > 0 ? threads : 1;
#ifdef _OPENMP
    omp_set_num_threads(nthreads);
#else
    (void)nthreads;
#endif

    const size_t nd = (size_t)n * (size_t)d;
    const size_t nk = (size_t)n * (size_t)K;
    const float fsigma = (float)sigma;
    const float ftheta = (float)theta;
    const double eps = 1e-12;

    // ------------------------------------------------------------------
    // 1. Unit-normalise rows (Zcos is kept as the working current embedding).
    // ------------------------------------------------------------------
    std::unique_ptr<float[]> Zcos_buf(new float[nd]);
    float* Zcos = Zcos_buf.get();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) Zcos[(size_t)i * d + j] = (float)Z[(size_t)i * d + j];
        l2_normalize_row(&Zcos[(size_t)i * d], d);
    }

    // ------------------------------------------------------------------
    // 2. Initialise clusters (k-means++ + Lloyd).  For large n, a deterministic
    //    strided subsample of at most init_max_cells cells is used; the main
    //    iterations still run on every cell.
    // ------------------------------------------------------------------
    std::vector<float> Y((size_t)K * d, 0.0f);
    Rng rng(seed);
    if (init_Y) {
        std::memcpy(Y.data(), init_Y, sizeof(float) * (size_t)K * d);
        for (int k = 0; k < K; ++k) l2_normalize_row(&Y[(size_t)k * d], d);
    } else {
        int m = n;
        if (init_max_cells > 0 && init_max_cells < n) m = init_max_cells;
        std::vector<float> Zinit;
        const float* ZI = Zcos;
        if (m < n) {
            Zinit.resize((size_t)m * d);
            for (int j = 0; j < m; ++j) {
                const size_t src = ((size_t)j * (size_t)n) / (size_t)m;
                std::memcpy(&Zinit[(size_t)j * d], &Zcos[src * d], sizeof(float) * d);
            }
            ZI = Zinit.data();
        }
        std::vector<float> mind2(m, std::numeric_limits<float>::infinity());
        {
            int first = (int)(rng.next() % (uint64_t)m);
            std::memcpy(&Y[0], &ZI[(size_t)first * d], sizeof(float) * d);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < m; ++i) {
                const float* row = &ZI[(size_t)i * d];
                float dot = 0.0f;
                for (int j = 0; j < d; ++j) dot += row[j] * ZI[(size_t)first * d + j];
                float d2 = 2.0f - 2.0f * dot;
                if (d2 < 0.0f) d2 = 0.0f;
                mind2[i] = d2;
            }
            int n_local = 2 + (int)std::floor(std::log((double)K));
            if (n_local < 2) n_local = 2;
            std::vector<int> cand_idx(n_local, 0);
            std::vector<float> cand_d2((size_t)n_local * m, 0.0f);
            std::vector<float> candT((size_t)d * 8, 0.0f);
            for (int k = 1; k < K; ++k) {
                double total = 0.0;
                for (int i = 0; i < m; ++i) total += (double)mind2[i];
                for (int t = 0; t < n_local; ++t) {
                    int pick = 0;
                    if (total > 0.0) {
                        double r = total * (double)rng.uniform();
                        double cum = 0.0;
                        for (int i = 0; i < m; ++i) {
                            cum += (double)mind2[i];
                            if (cum >= r) {
                                pick = i;
                                break;
                            }
                        }
                    } else {
                        pick = (int)(rng.next() % (uint64_t)m);
                    }
                    cand_idx[t] = pick;
                }
#ifdef __AVX2__
                for (int t0 = 0; t0 < n_local; t0 += 8) {
                    const int tc = std::min(8, n_local - t0);
                    for (int j = 0; j < d; ++j) {
                        for (int q = 0; q < 8; ++q) {
                            candT[(size_t)j * 8 + q] =
                                (q < tc) ? ZI[(size_t)cand_idx[t0 + q] * d + j] : 0.0f;
                        }
                    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (int i = 0; i < m; ++i) {
                        const float* row = &ZI[(size_t)i * d];
                        __m256 acc = _mm256_setzero_ps();
                        for (int j = 0; j < d; ++j) {
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(row[j]),
                                                  _mm256_loadu_ps(&candT[(size_t)j * 8]), acc);
                        }
                        float dots[8];
                        _mm256_storeu_ps(dots, acc);
                        const float mv = mind2[i];
                        for (int q = 0; q < tc; ++q) {
                            float d2 = 2.0f - 2.0f * dots[q];
                            if (d2 < 0.0f) d2 = 0.0f;
                            cand_d2[(size_t)(t0 + q) * m + i] = std::min(mv, d2);
                        }
                    }
                }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int i = 0; i < m; ++i) {
                    const float* row = &ZI[(size_t)i * d];
                    const float mv = mind2[i];
                    for (int t = 0; t < n_local; ++t) {
                        const float* cand = &ZI[(size_t)cand_idx[t] * d];
                        float dot = 0.0f;
                        for (int j = 0; j < d; ++j) dot += row[j] * cand[j];
                        float d2 = 2.0f - 2.0f * dot;
                        if (d2 < 0.0f) d2 = 0.0f;
                        cand_d2[(size_t)t * m + i] = std::min(mv, d2);
                    }
                }
#endif
                int best_t = 0;
                double best_pot = std::numeric_limits<double>::infinity();
                for (int t = 0; t < n_local; ++t) {
                    const float* arr = &cand_d2[(size_t)t * m];
                    double pot = 0.0;
                    for (int i = 0; i < m; ++i) pot += (double)arr[i];
                    if (pot < best_pot) {
                        best_pot = pot;
                        best_t = t;
                    }
                }
                int best_pick = cand_idx[best_t];
                std::memcpy(&Y[(size_t)k * d], &ZI[(size_t)best_pick * d], sizeof(float) * d);
                const float* best_arr = &cand_d2[(size_t)best_t * m];
                for (int i = 0; i < m; ++i) mind2[i] = best_arr[i];
            }
        }

        if (kmeans_max_iter > 0) {
            std::vector<int> labels(m, 0);
            std::vector<float> cn2(K, 0.0f);
            std::vector<double> acc((size_t)K * d, 0.0);
            std::vector<int> cnt(K, 0);
            std::vector<float> YtL((size_t)d * K, 0.0f);
            for (int it = 0; it < kmeans_max_iter; ++it) {
                for (int k = 0; k < K; ++k) {
                    float s = 0.0f;
                    for (int j = 0; j < d; ++j) {
                        float v = Y[(size_t)k * d + j];
                        s += v * v;
                    }
                    cn2[k] = s;
                }
                for (int k = 0; k < K; ++k) {
                    const float* c = &Y[(size_t)k * d];
                    for (int j = 0; j < d; ++j) YtL[(size_t)j * K + k] = c[j];
                }
                long long changes = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : changes)
#endif
                for (int i = 0; i < m; ++i) {
                    const float* row = &ZI[(size_t)i * d];
                    int best = 0;
                    float bestv = std::numeric_limits<float>::infinity();
                    int k = 0;
#ifdef __AVX2__
                    const __m256 vtwo = _mm256_set1_ps(2.0f);
                    for (; k + 8 <= K; k += 8) {
                        __m256 accv = _mm256_setzero_ps();
                        for (int j = 0; j < d; ++j) {
                            accv = _mm256_fmadd_ps(_mm256_set1_ps(row[j]),
                                                   _mm256_loadu_ps(&YtL[(size_t)j * K + k]), accv);
                        }
                        __m256 dv = _mm256_sub_ps(_mm256_loadu_ps(&cn2[k]),
                                                  _mm256_mul_ps(vtwo, accv));
                        float tmp[8];
                        _mm256_storeu_ps(tmp, dv);
                        for (int q = 0; q < 8; ++q) {
                            if (tmp[q] < bestv) {
                                bestv = tmp[q];
                                best = k + q;
                            }
                        }
                    }
#endif
                    for (; k < K; ++k) {
                        const float* c = &Y[(size_t)k * d];
                        float dot = 0.0f;
                        for (int j = 0; j < d; ++j) dot += row[j] * c[j];
                        float v = cn2[k] - 2.0f * dot;
                        if (v < bestv) {
                            bestv = v;
                            best = k;
                        }
                    }
                    if (labels[i] != best) {
                        labels[i] = best;
                        ++changes;
                    }
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                std::fill(cnt.begin(), cnt.end(), 0);
                for (int i = 0; i < m; ++i) {
                    int k = labels[i];
                    const float* row = &ZI[(size_t)i * d];
                    double* a = &acc[(size_t)k * d];
                    for (int j = 0; j < d; ++j) a[j] += (double)row[j];
                    cnt[k] += 1;
                }
                for (int k = 0; k < K; ++k) {
                    if (cnt[k] > 0) {
                        double inv = 1.0 / (double)cnt[k];
                        for (int j = 0; j < d; ++j) Y[(size_t)k * d + j] = (float)(acc[(size_t)k * d + j] * inv);
                    }
                }
                if (changes == 0) break;
            }
        }
        for (int k = 0; k < K; ++k) l2_normalize_row(&Y[(size_t)k * d], d);
    }

    // ------------------------------------------------------------------
    // 3. Workspace.
    // ------------------------------------------------------------------
    // All large buffers are left uninitialised and first-touched inside the
    // parallel regions below so that they are spread across NUMA nodes.
    std::unique_ptr<float[]> R_buf(new float[nk]);
    std::unique_ptr<float[]> R_new_buf(new float[nk]);
    float* R = R_buf.get();
    float* R_new = R_new_buf.get();
    std::vector<float> F((size_t)B * K, 1.0f);
    std::vector<float> O((size_t)B * K, 0.0f);
    std::vector<float> sizes(K, 0.0f);
    std::vector<float> batch_props(B, 0.0f);
    std::vector<double> batch_n(B, 0.0);
    for (int i = 0; i < n; ++i) batch_n[batch_codes[i]] += 1.0;
    for (int b = 0; b < B; ++b) batch_props[b] = (float)(batch_n[b] / (double)n);

    // The caller-provided output buffer doubles as the working corrected
    // embedding: this saves one n*d double allocation (240 MB at 1M cells).
    double* Zcorr = out;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        std::memcpy(&Zcorr[(size_t)i * d], &Z[(size_t)i * d], sizeof(double) * (size_t)d);
    }

    // B-major layouts improve cache locality for per-batch correction terms.
    std::vector<double> counts((size_t)B * K, 0.0);
    std::vector<double> sums((size_t)B * K * d, 0.0);
    std::vector<double> delta((size_t)B * K * d, 0.0);
    std::vector<double> m_k((size_t)K * d, 0.0);
    std::unique_ptr<double[]> corr_sq_buf(new double[n]);
    double* corr_sq = corr_sq_buf.get();
    std::unique_ptr<float[]> rowmax_buf(new float[n]);
    float* rowmax = rowmax_buf.get();
    std::vector<float> Yt((size_t)d * K, 0.0f);

    // Deterministic block-tiled reductions.  The block count is a function of n
    // only (never of the thread count), so results stay thread-invariant.  For
    // small/medium n the block count is raised to ~128 so the centroid / penalty
    // / statistics reductions parallelise well on 16-64 threads.
    size_t nblocks_c = (size_t)((n + 8191) / 8192);
    if (nblocks_c < 128) nblocks_c = std::min<size_t>(128, (size_t)n);
    const size_t cblock_cells = ((size_t)n + nblocks_c - 1) / nblocks_c;
    nblocks_c = ((size_t)n + cblock_cells - 1) / cblock_cells;
    const int CBLOCK = (int)cblock_cells;
    size_t nblocks_cf = nblocks_c;
    int CBLOCK_F = CBLOCK;
    if (CBLOCK_F > 2048) {
        CBLOCK_F = 2048;
        nblocks_cf = ((size_t)n + (size_t)CBLOCK_F - 1) / (size_t)CBLOCK_F;
    }
    std::unique_ptr<float[]> partialC_buf(new float[nblocks_cf * (size_t)K * d]);
    float* partialC = partialC_buf.get();
    // Stats partial memory budget ~192 MB (doubles); block count is fixed by n/K/B/d,
    // never by the thread count, preserving determinism.
    const size_t stat_per_block = (size_t)K * (size_t)B * (size_t)(d + 1);
    const size_t stat_budget_elems = ((size_t)192 * 1024 * 1024) / sizeof(double);
    size_t nblocks_s = stat_budget_elems / std::max<size_t>(1, stat_per_block);
    if (nblocks_s < 1) nblocks_s = 1;
    if (nblocks_s > nblocks_c) nblocks_s = nblocks_c;
    const size_t stat_block_cells = ((size_t)n + nblocks_s - 1) / nblocks_s;
    nblocks_s = ((size_t)n + stat_block_cells - 1) / stat_block_cells;
    std::unique_ptr<double[]> partialCnt_buf(new double[nblocks_s * (size_t)B * K]);
    double* partialCnt = partialCnt_buf.get();
    std::unique_ptr<double[]> partialSum_buf(new double[nblocks_s * (size_t)B * K * d]);
    double* partialSum = partialSum_buf.get();

    // Deterministic block partials for the diversity O accumulation.
    const int OBLOCK = CBLOCK;
    const size_t nblocks_o = nblocks_c;
    std::unique_ptr<float[]> partialO_buf(new float[nblocks_o * (size_t)B * K]);
    float* partialO = partialO_buf.get();

    auto normalise_cur = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < d; ++j) Zcos[(size_t)i * d + j] = (float)Zcorr[(size_t)i * d + j];
            l2_normalize_row(&Zcos[(size_t)i * d], d);
        }
    };

    // Deterministic centroid M-step: fixed cell blocks, fixed merge order.
    auto update_centroids = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int blk = 0; blk < (int)nblocks_cf; ++blk) {
            const int i0 = blk * CBLOCK_F;
            const int i1 = std::min(n, i0 + CBLOCK_F);
            float* acc = &partialC[(size_t)blk * K * d];
            std::fill(acc, acc + (size_t)K * d, 0.0f);
            for (int i = i0; i < i1; ++i) {
                const float* r = &R[(size_t)i * K];
                const float* row = &Zcos[(size_t)i * d];
                for (int k = 0; k < K; ++k) {
                    float rv = r[k];
                    if (rv == 0.0f) continue;
                    float* a = acc + (size_t)k * d;
                    for (int j = 0; j < d; ++j) a[j] += rv * row[j];
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            float* yk = &Y[(size_t)k * d];
            for (int j = 0; j < d; ++j) {
                double s = 0.0;
                for (size_t blk = 0; blk < nblocks_cf; ++blk) s += (double)partialC[(blk * K + k) * d + j];
                yk[j] = (float)s;
            }
            l2_normalize_row(yk, d);
        }
    };

    auto do_assign = [&](const float* Ycur, float* Rout, const float* prevR) {
        // Transpose centroids to [d][K] so the centroid loop is contiguous and
        // vectorisable.  Per-dot accumulation order stays j = 0..d-1, so the
        // floating-point results are unchanged relative to the scalar loop.
        for (int k = 0; k < K; ++k) {
            const float* c = &Ycur[(size_t)k * d];
            for (int j = 0; j < d; ++j) Yt[(size_t)j * K + k] = c[j];
        }
#ifdef __AVX2__
        const __m256 vtwo = _mm256_set1_ps(2.0f);
        const __m256 vnegone = _mm256_set1_ps(-1.0f);
        const __m256 vfsigma = _mm256_set1_ps(fsigma);
#endif
        const bool diff_here = (prevR != nullptr) && (theta <= 0.0);
        const size_t BK = (size_t)B * K;
        // Pass 0: softmax assignment (block-parallel) and, when theta > 0, the
        // first diversity-penalty O accumulation in the same pass (same block
        // grid and cell order as the former separate loop -> identical sums).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int blk = 0; blk < (int)nblocks_o; ++blk) {
            const int i0 = blk * OBLOCK;
            const int i1 = std::min(n, i0 + OBLOCK);
            float* base = nullptr;
            if (theta > 0.0) {
                base = &partialO[(size_t)blk * BK];
                std::fill(base, base + BK, 0.0f);
            }
            for (int i = i0; i < i1; ++i) {
                const float* row = &Zcos[(size_t)i * d];
                float* r = &Rout[(size_t)i * K];
                int k = 0;
#ifdef __AVX2__
                for (; k + 8 <= K; k += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (int j = 0; j < d; ++j) {
                        const __m256 y = _mm256_loadu_ps(&Yt[(size_t)j * K + k]);
                        const __m256 rv = _mm256_set1_ps(row[j]);
                        acc = _mm256_fmadd_ps(rv, y, acc);
                    }
                    __m256 lg = _mm256_sub_ps(vtwo, _mm256_mul_ps(vtwo, acc));
                    lg = _mm256_mul_ps(lg, vnegone);
                    lg = _mm256_div_ps(lg, vfsigma);
                    _mm256_storeu_ps(&r[k], lg);
                }
#endif
                for (; k < K; ++k) {
                    const float* c = &Ycur[(size_t)k * d];
                    float dot = 0.0f;
                    for (int j = 0; j < d; ++j) dot += row[j] * c[j];
                    float logit = -(2.0f - 2.0f * dot) / fsigma;
                    r[k] = logit;
                }
                float maxv = -std::numeric_limits<float>::infinity();
                for (int kk = 0; kk < K; ++kk) {
                    float lg = r[kk];
                    if (lg > maxv) maxv = lg;
                }
                int kk = 0;
#ifdef __AVX2__
                for (; kk + 8 <= K; kk += 8) {
                    __m256 v = _mm256_loadu_ps(&r[kk]);
                    v = _mm256_sub_ps(v, _mm256_set1_ps(maxv));
                    v = mxh_exp_ps(v);
                    _mm256_storeu_ps(&r[kk], v);
                }
#endif
                for (; kk < K; ++kk) r[kk] = std::exp(r[kk] - maxv);
                float s = 0.0f;
                for (kk = 0; kk < K; ++kk) s += r[kk];
                float inv = 1.0f / std::max(s, 1e-12f);
                float rmax = 0.0f;
                if (!diff_here) {
                    kk = 0;
#ifdef __AVX2__
                    const __m256 vinv = _mm256_set1_ps(inv);
                    for (; kk + 8 <= K; kk += 8) {
                        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(&r[kk]), vinv);
                        _mm256_storeu_ps(&r[kk], v);
                    }
#endif
                    for (; kk < K; ++kk) r[kk] *= inv;
                } else {
                    for (kk = 0; kk < K; ++kk) {
                        r[kk] *= inv;
                        float df = std::fabs(r[kk] - prevR[(size_t)i * K + kk]);
                        if (df > rmax) rmax = df;
                    }
                    rowmax[i] = rmax;
                }
                if (theta > 0.0) {
                    float* ob = base + (size_t)batch_codes[i] * K;
                    for (int kx = 0; kx < K; ++kx) ob[kx] += r[kx];
                }
            }
        }
        if (theta > 0.0) {
            for (int p = 0; p < passes; ++p) {
                const bool last = (p == passes - 1);
                std::fill(O.begin(), O.end(), 0.0f);
                for (size_t blk = 0; blk < nblocks_o; ++blk) {
                    const float* base = &partialO[blk * BK];
                    for (size_t idx = 0; idx < BK; ++idx) O[idx] += base[idx];
                }
                std::fill(sizes.begin(), sizes.end(), 0.0f);
                for (int b = 0; b < B; ++b) {
                    const float* ob = &O[(size_t)b * K];
                    for (int k = 0; k < K; ++k) sizes[k] += ob[k];
                }
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < K; ++k) {
                        float o = O[(size_t)b * K + k];
                        float e = batch_props[b] * sizes[k];
                        float f;
                        if (penalty_mode == 0) {
                            f = std::pow(std::max(e, 1e-12f) / std::max(o, 1e-12f), ftheta);
                        } else {
                            // Scale-invariant stabilized penalty (bounded in (0, 1]).
                            f = std::pow((e + 1.0f) / (o + e + 1.0f), ftheta);
                        }
                        if (!(f == f)) f = 1.0f;
                        if (f < 1e-8f) f = 1e-8f;
                        if (f > 1e8f) f = 1e8f;
                        F[(size_t)b * K + k] = f;
                    }
                }
                // Apply F; for non-final passes also accumulate the O partials of
                // the updated responsibilities in the same block-parallel pass.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int blk = 0; blk < (int)nblocks_o; ++blk) {
                    const int i0 = blk * OBLOCK;
                    const int i1 = std::min(n, i0 + OBLOCK);
                    float* base = nullptr;
                    if (!last) {
                        base = &partialO[(size_t)blk * BK];
                        std::fill(base, base + BK, 0.0f);
                    }
                    for (int i = i0; i < i1; ++i) {
                        float* r = &Rout[(size_t)i * K];
                        const float* fb = &F[(size_t)batch_codes[i] * K];
                        float s = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            float v = r[k] * fb[k];
                            r[k] = v;
                            s += v;
                        }
                        float inv = 1.0f / std::max(s, 1e-12f);
                        float rmax = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            r[k] *= inv;
                            if (last && prevR) {
                                float df = std::fabs(r[k] - prevR[(size_t)i * K + k]);
                                if (df > rmax) rmax = df;
                            }
                        }
                        if (last && prevR) rowmax[i] = rmax;
                        if (!last) {
                            float* ob = base + (size_t)batch_codes[i] * K;
                            for (int k = 0; k < K; ++k) ob[k] += r[k];
                        }
                    }
                }
            }
        }
    };

    auto compute_stats = [&](const double* target) {
        const size_t BK = (size_t)B * K;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int blk = 0; blk < (int)nblocks_s; ++blk) {
            const size_t i0 = (size_t)blk * stat_block_cells;
            const size_t i1 = std::min((size_t)n, i0 + stat_block_cells);
            double* pc = &partialCnt[(size_t)blk * BK];
            double* ps = &partialSum[(size_t)blk * BK * d];
            std::fill(pc, pc + BK, 0.0);
            std::fill(ps, ps + BK * (size_t)d, 0.0);
            for (size_t i = i0; i < i1; ++i) {
                const float* r = &R[i * K];
                const int b = batch_codes[i];
                double* cb = pc + (size_t)b * K;
                const double* trow = &target[i * d];
                for (int k = 0; k < K; ++k) {
                    float rv = r[k];
                    if (rv == 0.0f) continue;
                    cb[k] += (double)rv;
                    double* srow = ps + ((size_t)b * K + k) * d;
                    for (int j = 0; j < d; ++j) srow[j] += (double)rv * trow[j];
                }
            }
        }
        std::fill(counts.begin(), counts.end(), 0.0);
        std::fill(sums.begin(), sums.end(), 0.0);
        for (size_t blk = 0; blk < nblocks_s; ++blk) {
            const double* pc = &partialCnt[blk * BK];
            const double* ps = &partialSum[blk * BK * d];
            for (size_t idx = 0; idx < BK; ++idx) counts[idx] += pc[idx];
            const size_t total_s = BK * (size_t)d;
            for (size_t idx = 0; idx < total_s; ++idx) sums[idx] += ps[idx];
        }
        for (int k = 0; k < K; ++k) {
            double n_k = 0.0;
            for (int b = 0; b < B; ++b) n_k += counts[(size_t)b * K + k];
            double* mk = &m_k[(size_t)k * d];
            for (int j = 0; j < d; ++j) mk[j] = 0.0;
            double inv_nk = 1.0 / std::max(n_k, eps);
            for (int b = 0; b < B; ++b) {
                const double* srow = &sums[((size_t)b * K + k) * d];
                for (int j = 0; j < d; ++j) mk[j] += srow[j] * inv_nk;
            }
            for (int b = 0; b < B; ++b) {
                const double c = counts[(size_t)b * K + k];
                double sh = 0.0;
                if (c > 0.0) {
                    bool keep = true;
                    if (batch_prune > 0.0 && batch_n[b] > 0.0) {
                        if (c / batch_n[b] < batch_prune) keep = false;
                    }
                    if (keep) {
                        double lam_eff;
                        if (lambda_mode == 1) {
                            const double e_kb = n_k * (batch_n[b] / (double)n);
                            lam_eff = alpha * e_kb;
                        } else {
                            lam_eff = lamb;
                        }
                        sh = c / std::max(c + lam_eff, eps);
                    }
                }
                const double inv_c = 1.0 / std::max(c, eps);
                const double* srow = &sums[((size_t)b * K + k) * d];
                double* drow = &delta[((size_t)b * K + k) * d];
                for (int j = 0; j < d; ++j) drow[j] = sh * (srow[j] * inv_c - mk[j]);
            }
        }
    };

    int iters_run = 0;
    double prev_rel = 0.0;
    for (int it = 0; it < max_iter_harmony; ++it) {
        do_assign(Y.data(), R, nullptr);
        for (int ki = 0; ki < max_iter_kmeans; ++ki) {
            update_centroids();
            do_assign(Y.data(), R_new, R);
            float maxdiff = 0.0f;
            for (int i = 0; i < n; ++i)
                if (rowmax[i] > maxdiff) maxdiff = rowmax[i];
            std::swap(R, R_new);
            if (maxdiff < (float)tol_kmeans) break;
        }
        update_centroids();

        const double* target = (target_mode == 1) ? Zcorr : Z;
        compute_stats(target);

        // Per-cell correction with per-thread scratch (deterministic).
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<double> crow(d, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 0; i < n; ++i) {
                const int b = batch_codes[i];
                for (int j = 0; j < d; ++j) crow[j] = 0.0;
                const float* r = &R[(size_t)i * K];
                for (int k = 0; k < K; ++k) {
                    float rv = r[k];
                    if (rv == 0.0f) continue;
                    const double* drow = &delta[((size_t)b * K + k) * d];
                    double w = (double)rv;
                    for (int j = 0; j < d; ++j) crow[j] += w * drow[j];
                }
                double* zc = &Zcorr[(size_t)i * d];
                const double* zo = &Z[(size_t)i * d];
                double c2 = 0.0;
                if (target_mode == 1) {
                    for (int j = 0; j < d; ++j) {
                        zc[j] -= crow[j];
                        c2 += crow[j] * crow[j];
                    }
                } else {
                    for (int j = 0; j < d; ++j) {
                        zc[j] = zo[j] - crow[j];
                        c2 += crow[j] * crow[j];
                    }
                }
                corr_sq[i] = c2;
            }
        }
        double corr2 = 0.0, z2 = 0.0;
        for (int i = 0; i < n; ++i) corr2 += corr_sq[i];
        {
            std::vector<double> pz(nblocks_c, 0.0);
            std::vector<int> pbad(nblocks_c, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int blk = 0; blk < (int)nblocks_c; ++blk) {
                const size_t i0 = (size_t)blk * CBLOCK;
                const size_t i1 = std::min((size_t)n, i0 + CBLOCK);
                double s = 0.0;
                int bad = 0;
                for (size_t idx = i0 * (size_t)d; idx < i1 * (size_t)d; ++idx) {
                    double v = Zcorr[idx];
                    if (!std::isfinite(v)) bad = 1;
                    s += v * v;
                }
                pz[blk] = s;
                pbad[blk] = bad;
            }
            for (size_t blk = 0; blk < nblocks_c; ++blk) {
                if (pbad[blk]) return -2;
                z2 += pz[blk];
            }
        }
        double rel = std::sqrt(corr2) / std::max(std::sqrt(z2), 1e-12);
        if (out_rel_corr) out_rel_corr[it] = rel;
        iters_run = it + 1;
        bool stop = (rel < tol_harmony);
        if (!stop && tol_delta_harmony > 0.0 && it >= 1 &&
            std::fabs(rel - prev_rel) < tol_delta_harmony) {
            stop = true;
        }
        prev_rel = rel;
        if (stop) break;
        if (it + 1 < max_iter_harmony) normalise_cur();
    }

    if (out_Y) {
        std::memcpy(out_Y, Y.data(), sizeof(float) * (size_t)K * (size_t)d);
    }
    if (out_delta) {
        std::memcpy(out_delta, delta.data(), sizeof(double) * (size_t)B * (size_t)K * (size_t)d);
    }
    if (out_iters) *out_iters = iters_run;
    return iters_run;
}

MXSCOPE_EXPORT int harmonia_run(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    int K, double theta, double lamb, double sigma,
    int max_iter_harmony, int max_iter_kmeans, int passes,
    double tol_kmeans, double tol_harmony, double tol_delta_harmony, int target_mode,
    int kmeans_max_iter, const float* init_Y, unsigned int seed, int threads,
    int lambda_mode, double alpha, double batch_prune, int penalty_mode, int init_max_cells,
    double* out, int* out_iters, double* out_rel_corr) {
    return harmonia_run_impl(Z, n, d, batch_codes, B, K, theta, lamb, sigma,
                             max_iter_harmony, max_iter_kmeans, passes, tol_kmeans,
                             tol_harmony, tol_delta_harmony, target_mode, kmeans_max_iter,
                             init_Y, seed, threads, lambda_mode, alpha, batch_prune,
                             penalty_mode, init_max_cells, out, out_iters, out_rel_corr,
                             nullptr, nullptr);
}

MXSCOPE_EXPORT int harmonia_run_ex(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    int K, double theta, double lamb, double sigma,
    int max_iter_harmony, int max_iter_kmeans, int passes,
    double tol_kmeans, double tol_harmony, double tol_delta_harmony, int target_mode,
    int kmeans_max_iter, const float* init_Y, unsigned int seed, int threads,
    int lambda_mode, double alpha, double batch_prune, int penalty_mode, int init_max_cells,
    double* out, int* out_iters, double* out_rel_corr,
    float* out_Y, double* out_delta) {
    return harmonia_run_impl(Z, n, d, batch_codes, B, K, theta, lamb, sigma,
                             max_iter_harmony, max_iter_kmeans, passes, tol_kmeans,
                             tol_harmony, tol_delta_harmony, target_mode, kmeans_max_iter,
                             init_Y, seed, threads, lambda_mode, alpha, batch_prune,
                             penalty_mode, init_max_cells, out, out_iters, out_rel_corr,
                             out_Y, out_delta);
}

// Apply a fitted reference model (centroids Y [K*d] float + delta [B*K*d] double)
// to new cells: soft assignment on normalised PCs followed by the same
// responsibility-weighted cluster/batch correction as the main kernel.
MXSCOPE_EXPORT int harmonia_project(
    const double* Z, int n, int d,
    const int* batch_codes, int B,
    const float* Y, int K,
    const double* delta, double sigma, int threads,
    double* out) {
    if (!Z || !batch_codes || !Y || !delta || !out || n < 1 || d < 1 || K < 1 ||
        B < 1 || !(sigma > 0.0)) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (batch_codes[i] < 0 || batch_codes[i] >= B) return -1;
    }
    int nthreads = threads > 0 ? threads : 1;
#ifdef _OPENMP
    omp_set_num_threads(nthreads);
#else
    (void)nthreads;
#endif
    const float fsigma = (float)sigma;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> row(d);
        std::vector<float> r(K);
        std::vector<double> crow(d);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const double* zin = &Z[(size_t)i * d];
            for (int j = 0; j < d; ++j) row[j] = (float)zin[j];
            l2_normalize_row(row.data(), d);
            float maxv = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < K; ++k) {
                const float* c = &Y[(size_t)k * d];
                float dot = 0.0f;
                for (int j = 0; j < d; ++j) dot += row[j] * c[j];
                float lg = -(2.0f - 2.0f * dot) / fsigma;
                r[k] = lg;
                if (lg > maxv) maxv = lg;
            }
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                float v = std::exp(r[k] - maxv);
                r[k] = v;
                s += v;
            }
            float inv = 1.0f / std::max(s, 1e-12f);
            for (int k = 0; k < K; ++k) r[k] *= inv;
            for (int j = 0; j < d; ++j) crow[j] = 0.0;
            const int b = batch_codes[i];
            for (int k = 0; k < K; ++k) {
                float rv = r[k];
                if (rv == 0.0f) continue;
                const double* drow = &delta[((size_t)b * K + k) * d];
                double w = (double)rv;
                for (int j = 0; j < d; ++j) crow[j] += w * drow[j];
            }
            double* o = &out[(size_t)i * d];
            for (int j = 0; j < d; ++j) o[j] = zin[j] - crow[j];
        }
    }
    return 0;
}

}  // extern "C"
