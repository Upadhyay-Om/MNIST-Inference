// Standalone GEMM benchmark for the first linear layer of the MNIST model.
//
// Mathematical operation:
//
//     C[M, N] = A[M, K] * W[N, K]^T
//
// A is a batch of M input vectors, each with K features.
// W contains N output-neuron weight vectors, each with K weights.
// C contains M output vectors, each with N values.
//
// For the first MNIST layer in this benchmark:
//     M = 1024  (number of images in the batch)
//     K = 784   (input features per image: 28 * 28 pixels)
//     N = 256   (number of output neurons)
//
// The file compares three ways to calculate the same matrix product:
//   1. gemm_naive             - calculate one output dot product at a time.
//   2. gemm_blocked           - the same dot products, but visit output tiles
//                              and split the K/reduction dimension into chunks.
//   3. gemm_blocked_packed    - transpose/pack W, then use an outer-product loop
//                              so adjacent output columns are contiguous in memory.
//
// Run (after compiling): ./cpp/gemm_bench
//
// Example compile command on a machine with a recent GCC/Clang:
//   g++ -O3 -march=native -DNDEBUG -std=c++17 gemm_bench.cpp -o gemm_bench
//
// This is a single-threaded benchmark: it does not use OpenMP or a BLAS library.

#include <algorithm>  // std::fill, std::min, std::max
#include <chrono>     // high-resolution elapsed-time measurement
#include <cmath>      // std::fabs
#include <cstdint>
#include <iomanip>    // std::setw, std::setprecision
#include <iostream>
#include <limits>      // std::numeric_limits
#include <random>      // reproducible random input generation
#include <string>
#include <vector>

namespace {

// Matrix dimensions. A is M x K, W is N x K, and C is M x N.
// W is kept in the same row-major layout as the model's original weights:
// all K weights for output neuron 0, then all K weights for neuron 1, etc.
constexpr int M = 1024;  // batch size: number of input images
constexpr int N = 256;   // output features: number of neurons in this layer
constexpr int K = 784;   // input features: pixels/features per image

constexpr int WARMUP = 3;  // untimed runs to warm up code/data/CPU state
constexpr int RUNS = 10;   // number of timed runs; we report the fastest

// One multiply and one add are counted as two floating-point operations.
// Each output C[m,n] performs K multiply-adds, and there are M*N outputs.
constexpr double FLOPS = 2.0 * M * N * K;

// A small observable use of the output. touch() updates this after timing,
// helping ensure that benchmark results are actually consumed.
volatile float g_sink = 0.0f;

// ---------------------------------------------------------------------------
// 1. NAIVE MATRIX MULTIPLICATION
// ---------------------------------------------------------------------------
// Computes:
//     C[m,n] = sum over k of A[m,k] * W[n,k]
//
// The arrays are one-dimensional (flat) row-major arrays, so:
//     A[m,k] is A[m * K + k]
//     W[n,k] is W[n * K + k]
//     C[m,n] is C[m * N + n]
//
// This is a dot-product implementation: for each output (m,n), take one
// input row and one weight row, multiply matching elements, and sum them.
void gemm_naive(const float* A, const float* W, float* C) {
    for (int m = 0; m < M; ++m) {                 // choose an input image/row
        const float* a = A + m * K;               // pointer to A[m, 0]

        for (int n = 0; n < N; ++n) {             // choose an output neuron/column
            const float* w = W + n * K;           // pointer to W[n, 0]
            float acc = 0.0f;                     // accumulator for C[m,n]

            for (int k = 0; k < K; ++k) {         // walk through all K features
                acc += a[k] * w[k];               // one multiply + accumulate
            }

            C[m * N + n] = acc;                   // store this output element
        }
    }
}

// ---------------------------------------------------------------------------
// 2. BLOCKED DOT-PRODUCT IMPLEMENTATION
// ---------------------------------------------------------------------------
// This calculates exactly the same dot products as gemm_naive, but visits
// groups (tiles) of output rows and columns.
//
// BM = tile size along M (how many input rows/images in a tile)
// BN = tile size along N (how many output neurons in a tile)
// BK = tile size along K (how many features to process in one chunk)
//
// The three outer loops choose a tile:
//   ii chooses a block of input rows.
//   jj chooses a block of output columns.
//   kk chooses a chunk of the reduction/features dimension.
//
// This version still computes one (i,j) dot product at a time. Blocking
// limits the working region, but it does not yet reuse a single A[i,k]
// across many output columns in the innermost loop.
void gemm_blocked(const float* A, const float* W, float* C,
                  int BM, int BN, int BK) {
    // This kernel accumulates partial sums into C over multiple K chunks.
    // Therefore C must start at zero for each new GEMM call.
    std::fill(C, C + M * N, 0.0f);

    for (int ii = 0; ii < M; ii += BM) {           // next tile of input rows
        for (int jj = 0; jj < N; jj += BN) {       // next tile of output columns
            for (int kk = 0; kk < K; kk += BK) {   // next chunk of input features

                // Clamp tile ends: the final tile may be smaller than BM/BN/BK.
                const int i_end = std::min(ii + BM, M);
                const int j_end = std::min(jj + BN, N);
                const int k_end = std::min(kk + BK, K);

                for (int i = ii; i < i_end; ++i) { // one input row within this tile
                    const float* a = A + i * K;   // row A[i, :]
                    float* c = C + i * N;         // output row C[i, :]

                    for (int j = jj; j < j_end; ++j) { // one output neuron in tile
                        const float* w = W + j * K;    // weight row W[j, :]
                        float acc = 0.0f;

                        // Calculate only this K chunk's contribution to C[i,j].
                        for (int k = kk; k < k_end; ++k) {
                            acc += a[k] * w[k];
                        }

                        // Add this chunk's partial sum to the output.
                        // The next kk tile will add another partial sum here.
                        c[j] += acc;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. PACK/TRANSPOSE THE WEIGHTS
// ---------------------------------------------------------------------------
// Original W layout is N x K:
//     W[n, k] is stored at W[n * K + k]
//
// Packed WT layout is K x N:
//     WT[k, n] is stored at WT[k * N + n]
//
// This changes which dimension is contiguous in memory.
// In the packed matrix, all N output-neuron weights for a fixed input feature
// k sit next to one another. That is useful for the outer-product kernel below.
//
// This rearrangement is performed once, outside the timed GEMM calls.
void pack_w(const float* W, float* WT) {
    for (int n = 0; n < N; ++n) {                 // original output-neuron row
        for (int k = 0; k < K; ++k) {             // feature within that row
            WT[k * N + n] = W[n * K + k];        // copy W[n,k] to WT[k,n]
        }
    }
}

// ---------------------------------------------------------------------------
// 4. PACKED + BLOCKED OUTER-PRODUCT IMPLEMENTATION
// ---------------------------------------------------------------------------
// This computes the same result, but changes the order of the loops.
//
// For a fixed input row i and feature k:
//     C[i, :] += A[i,k] * WT[k, :]
//
// In words:
//   - read one scalar from the input row: A[i,k]
//   - multiply it by a row of packed weights: WT[k, :]
//   - add those products to a contiguous run of output values: C[i, :]
//
// This is called an outer-product style update. The j loop walks through
// adjacent WT and C elements, which is friendly to CPU caches and SIMD.
// The BM/BN/BK loops still limit the rows, output columns, and K range
// processed in one tile.
void gemm_blocked_packed(const float* A, const float* WT, float* C,
                         int BM, int BN, int BK) {
    // Each output element receives contributions from all K features.
    // Clear C before accumulating those contributions.
    std::fill(C, C + M * N, 0.0f);

    for (int ii = 0; ii < M; ii += BM) {           // tile of input rows
        for (int jj = 0; jj < N; jj += BN) {       // tile of output columns
            for (int kk = 0; kk < K; kk += BK) {   // tile of input features

                const int i_end = std::min(ii + BM, M);
                const int j_end = std::min(jj + BN, N);
                const int k_end = std::min(kk + BK, K);

                for (int i = ii; i < i_end; ++i) { // current input row
                    const float* a = A + i * K;   // points to A[i,0]
                    float* c = C + i * N;         // points to C[i,0]

                    // Unlike the dot-product version, k is outside j.
                    // We take one input feature and update several outputs.
                    for (int k = kk; k < k_end; ++k) {
                        const float av = a[k];    // reuse this scalar for BN outputs
                        const float* wt = WT + k * N; // packed weights WT[k,0]

                        // j is contiguous in both WT[k,:] and C[i,:].
                        for (int j = jj; j < j_end; ++j) {
                            c[j] += av * wt[j];    // C[i,j] += A[i,k] * WT[k,j]
                        }
                    }
                }
            }
        }
    }
}

// Read a few output values after a benchmark run. This is deliberately called
// outside the timed interval in best_ms(), so its cost is not included.
void touch(const float* C) {
    // Sample every 4096th value. The stride is arbitrary; this is not validation.
    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; i += 4096) {
        g_sink = g_sink + C[i];
    }
}

// Run the supplied kernel several times and return its fastest measured time.
// Fn is the type of the lambda/function passed in (the actual GEMM call).
template <typename Fn>
double best_ms(Fn fn, const float* C) {
    // Warm-up is not timed. This can warm instruction/data caches and reduce
    // one-time effects such as cold-start overhead.
    for (int i = 0; i < WARMUP; ++i) {
        fn();
    }

    double best = std::numeric_limits<double>::infinity();

    for (int i = 0; i < RUNS; ++i) {
        const auto start = std::chrono::steady_clock::now();
        fn();  // only the GEMM function call is inside the timed interval
        const auto stop = std::chrono::steady_clock::now();

        touch(C);  // consume output after stop, so touch() is not timed

        const double ms =
            std::chrono::duration<double, std::milli>(stop - start).count();

        if (ms < best) {
            best = ms;  // keep the fastest of the RUNS measurements
        }
    }

    return best;
}

// Compare every output element against the reference result and return the
// largest absolute error: max_i |C[i] - ref[i]|.
float max_abs_diff(const float* C, const float* ref) {
    float worst = 0.0f;

    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * N; ++i) {
        worst = std::max(worst, std::fabs(C[i] - ref[i]));
    }

    return worst;
}

// Print one benchmark row:
//   name     - which implementation (naive / blocked / packed+blocked)
//   block    - BM/BN/BK values, or '-' for naive
//   C        - calculated output
//   ref      - reference output produced by naive GEMM
//   ms       - best measured time in milliseconds
void report(const std::string& name, const std::string& block,
            const std::vector<float>& C, const std::vector<float>& ref,
            double ms) {
    const float diff = max_abs_diff(C.data(), ref.data());

    // Convert elapsed time to GFLOP/s:
    // FLOPS / seconds / 1,000,000,000.
    const double gflops = FLOPS / (ms * 1e-3) / 1e9;

    std::cout << std::left << std::setw(18) << name
              << std::setw(12) << block
              << std::right << std::setw(10) << std::fixed << std::setprecision(3)
              << ms
              << std::setw(12) << std::setprecision(1) << gflops
              << "  " << std::scientific << std::setprecision(2) << diff << "\n";
}

}  // end of the anonymous namespace; these helpers are local to this file

int main() {
    // Allocate all matrices once. The benchmark does not allocate them inside
    // the timed region.
    std::vector<float> A(static_cast<std::size_t>(M) * K);   // input: M x K
    std::vector<float> W(static_cast<std::size_t>(N) * K);   // weights: N x K
    std::vector<float> C(static_cast<std::size_t>(M) * N);   // output: M x N
    std::vector<float> ref(static_cast<std::size_t>(M) * N); // reference output
    std::vector<float> WT(static_cast<std::size_t>(K) * N);  // packed weights: K x N

    // Fixed seed makes the generated inputs repeatable between executions.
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

    // First compute a trusted reference output with the naive implementation.
    // It is not a mathematically perfect reference, but it is the baseline
    // calculation against which the other loop orders are compared.
    gemm_naive(A.data(), W.data(), ref.data());

    // Benchmark the naive implementation.
    gemm_naive(A.data(), W.data(), C.data()); // populate C for report()
    report("naive", "-", C, ref,
           best_ms([&] { gemm_naive(A.data(), W.data(), C.data()); }, C.data()));

    // Try square tiles of several sizes. Each value is used for BM, BN, and BK.
    // For example, b=32 means BM=32, BN=32, BK=32.
    for (int b : {16, 32, 64, 128}) {
        auto fn = [&] {
            gemm_blocked(A.data(), W.data(), C.data(), b, b, b);
        };

        fn(); // calculate C before report() checks its numerical difference

        const std::string label =
            std::to_string(b) + "/" + std::to_string(b) + "/" + std::to_string(b);

        report("blocked", label, C, ref, best_ms(fn, C.data()));
    }

    // Convert W from N x K row-major layout to WT in K x N row-major layout.
    // Packing is done once and is intentionally excluded from GEMM timing.
    pack_w(W.data(), WT.data());

    // Benchmark packed + blocked outer-product GEMM for the same tile sizes.
    for (int b : {16, 32, 64, 128}) {
        auto fn = [&] {
            gemm_blocked_packed(A.data(), WT.data(), C.data(), b, b, b);
        };

        fn(); // calculate C before report() checks its numerical difference

        const std::string label =
            std::to_string(b) + "/" + std::to_string(b) + "/" + std::to_string(b);

        report("packed+blocked", label, C, ref, best_ms(fn, C.data()));
    }

    return 0;
}
