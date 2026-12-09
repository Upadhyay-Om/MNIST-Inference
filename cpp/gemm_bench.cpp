// Standalone GEMM benchmark for the first linear layer:
// C[M,N] = A[M,K] * W[N,K]^T, with W stored like the model weights.
//
// Run: ./cpp/gemm_bench
//
// Compares:
//   - naive dot-product
//   - cache-blocked dot-product
//   - packed W + cache-blocked outer product
//
// Times only the GEMM: inputs are allocated once, output is preallocated,
// and only the best of 10 runs is reported.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int M = 1024;  // batch
constexpr int N = 256;   // out features
constexpr int K = 784;   // in features

constexpr int WARMUP = 3;
constexpr int RUNS = 10;
constexpr double FLOPS = 2.0 * M * N * K;

volatile float g_sink = 0.0f;

// C[m,n] = sum_k A[m,k] * W[n,k]
void gemm_naive(const float* A, const float* W, float* C) {
    for (int m = 0; m < M; ++m) {
        const float* a = A + m * K;
        for (int n = 0; n < N; ++n) {
            const float* w = W + n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += a[k] * w[k];
            C[m * N + n] = acc;
        }
    }
}

// Same math, but process BM x BN output tiles and BK-deep slices.
void gemm_blocked(const float* A, const float* W, float* C,
                  int BM, int BN, int BK) {
    std::fill(C, C + M * N, 0.0f);

    for (int ii = 0; ii < M; ii += BM)
        for (int jj = 0; jj < N; jj += BN)
            for (int kk = 0; kk < K; kk += BK) {
                const int i_end = std::min(ii + BM, M);
                const int j_end = std::min(jj + BN, N);
                const int k_end = std::min(kk + BK, K);

                for (int i = ii; i < i_end; ++i) {
                    const float* a = A + i * K;
                    float* c = C + i * N;
                    for (int j = jj; j < j_end; ++j) {
                        const float* w = W + j * K;
                        float acc = 0.0f;
                        for (int k = kk; k < k_end; ++k)
                            acc += a[k] * w[k];
                        c[j] += acc;
                    }
                }
            }
}

// W is (N,K); pack it once to WT (K,N) so the inner loop over n is contiguous.
void pack_w(const float* W, float* WT) {
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            WT[k * N + n] = W[n * K + k];
}

// Packed + blocked outer-product form:
// C[m,:] += A[m,k] * WT[k,:]
void gemm_blocked_packed(const float* A, const float* WT, float* C,
                         int BM, int BN, int BK) {
    std::fill(C, C + M * N, 0.0f);

    for (int ii = 0; ii < M; ii += BM)
        for (int jj = 0; jj < N; jj += BN)
            for (int kk = 0; kk < K; kk += BK) {
                const int i_end = std::min(ii + BM, M);
                const int j_end = std::min(jj + BN, N);
                const int k_end = std::min(kk + BK, K);

                for (int i = ii; i < i_end; ++i) {
                    const float* a = A + i * K;
                    float* c = C + i * N;
                    for (int k = kk; k < k_end; ++k) {
                        const float av = a[k];
                        const float* wt = WT + k * N;
                        for (int j = jj; j < j_end; ++j)
                            c[j] += av * wt[j];
                    }
                }
            }
}

void touch(const float* C) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; i += 4096)
        g_sink = g_sink + C[i];
}

template <typename Fn>
double best_ms(Fn fn, const float* C) {
    for (int i = 0; i < WARMUP; ++i)
        fn();

    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < RUNS; ++i) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();

        touch(C);

        const double ms =
            std::chrono::duration<double, std::milli>(stop - start).count();
        if (ms < best)
            best = ms;
    }
    return best;
}

float max_abs_diff(const float* C, const float* ref) {
    float worst = 0.0f;
    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; ++i)
        worst = std::max(worst, std::fabs(C[i] - ref[i]));
    return worst;
}

void report(const std::string& name, const std::string& block,
            const std::vector<float>& C, const std::vector<float>& ref,
            double ms) {
    const float diff = max_abs_diff(C.data(), ref.data());
    const double gflops = FLOPS / (ms * 1e-3) / 1e9;

    std::cout << std::left << std::setw(18) << name
              << std::setw(12) << block
              << std::right << std::setw(10) << std::fixed << std::setprecision(3)
              << ms
              << std::setw(12) << std::setprecision(1) << gflops
              << "  " << std::scientific << std::setprecision(2) << diff << "\n";
}

}  // namespace

int main() {
    std::vector<float> A(static_cast<std::size_t>(M) * K);
    std::vector<float> W(static_cast<std::size_t>(N) * K);
    std::vector<float> C(static_cast<std::size_t>(M) * N);
    std::vector<float> ref(static_cast<std::size_t>(M) * N);
    std::vector<float> WT(static_cast<std::size_t>(K) * N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& value : A) value = dist(rng);
    for (float& value : W) value = dist(rng);

    std::cout << "M=" << M << " N=" << N << " K=" << K
              << "  FLOPs=" << FLOPS / 1e6 << " MFLOP\n";
    std::cout << std::left << std::setw(18) << "version"
              << std::setw(12) << "block"
              << std::right << std::setw(10) << "best_ms"
              << std::setw(12) << "GFLOP/s"
              << "  max_diff\n";

    gemm_naive(A.data(), W.data(), ref.data());
    gemm_naive(A.data(), W.data(), C.data());
    report("naive", "-", C, ref, best_ms([&] { gemm_naive(A.data(), W.data(), C.data()); }, C.data()));

    for (int b : {16, 32, 64, 128}) {
        auto fn = [&] { gemm_blocked(A.data(), W.data(), C.data(), b, b, b); };
        fn();
        const std::string label = std::to_string(b) + "/" + std::to_string(b) + "/" + std::to_string(b);
        report("blocked", label, C, ref, best_ms(fn, C.data()));
    }

    pack_w(W.data(), WT.data());

    for (int b : {16, 32, 64, 128}) {
        auto fn = [&] { gemm_blocked_packed(A.data(), WT.data(), C.data(), b, b, b); };
        fn();
        const std::string label = std::to_string(b) + "/" + std::to_string(b) + "/" + std::to_string(b);
        report("packed+blocked", label, C, ref, best_ms(fn, C.data()));
    }

    return 0;
}
