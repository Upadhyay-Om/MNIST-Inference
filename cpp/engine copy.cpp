// MNIST inference engine with multiple GEMM implementations and a benchmark.
//
// Implementations:
//   1. reference : original eight-accumulator dot-product implementation
//   2. basic     : straightforward 3-loop GEMM
//   3. blocked   : cache-tiled dot-product GEMM
//   4. packed    : packed weights + blocked outer-product GEMM
//   5. avx2_fma  : packed GEMM using AVX2/FMA (when compiled and supported)
//   6. openblas  : OpenBLAS SGEMM (optional; compile with -DUSE_OPENBLAS)
//
// Usage:
//   ./engine <manifest> <reference_dir> [reference|basic|blocked|packed|avx2_fma|openblas]
//   ./engine bench <manifest>
//
// Example builds:
//   g++ -O3 -march=native -std=c++17 -fopenmp engine.cpp -o engine
//   g++ -O3 -mavx2 -mfma -std=c++17 -fopenmp engine.cpp -o engine
//   g++ -O3 -march=native -std=c++17 -fopenmp -DUSE_OPENBLAS engine.cpp -lopenblas -o engine
//
// Set OMP_NUM_THREADS to control OpenMP, for example:
//   OMP_NUM_THREADS=1 ./engine bench model/manifest.txt
//   OMP_NUM_THREADS=6 ./engine bench model/manifest.txt
//
// Weight packing is done while loading the model, outside benchmark timing.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ENGINE_HAS_AVX2_FMA 1
#else
#define ENGINE_HAS_AVX2_FMA 0
#endif

#ifdef USE_OPENBLAS
#include <cblas.h>
#endif

namespace {

// -----------------------------------------------------------------------------
// Tensor and model data structures
// -----------------------------------------------------------------------------

// A row-major 2D float32 matrix.
// Element (r,c) is stored at data[r * cols + c].
struct Tensor {
    int rows = 0;
    int cols = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(int r, int c)
        : rows(r), cols(c), data(static_cast<std::size_t>(r) * c, 0.0f) {}

    float& at(int r, int c) {
        return data[static_cast<std::size_t>(r) * cols + c];
    }

    float at(int r, int c) const {
        return data[static_cast<std::size_t>(r) * cols + c];
    }
};

// Packed form of W (out_features, in_features).
// We store it as [in_features][padded_out_features], so for one input feature
// the weights of adjacent output neurons are adjacent in memory.
// stride is rounded up to a multiple of 8 for AVX2's eight-float vectors.
struct PackedWeights {
    int out_dim = 0;
    int in_dim = 0;
    int stride = 0;
    std::vector<float> values;  // [in_dim][stride]
    std::vector<float> bias;    // [stride], padded with zeros
};

struct Layer {
    std::string op;  // "linear" or "relu"
    Tensor w;        // linear weights: (out_features, in_features)
    Tensor b;        // linear bias: (out_features, 1)
    PackedWeights packed;
};

// -----------------------------------------------------------------------------
// Loading and packing
// -----------------------------------------------------------------------------

// Load raw little-endian float32 data. The file must contain rows*cols floats.
Tensor load_f32(const std::string& path, int rows, int cols) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open: " + path);
    }

    Tensor t(rows, cols);
    const std::streamsize bytes = static_cast<std::streamsize>(t.data.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(t.data.data()), bytes);
    if (in.gcount() != bytes) {
        throw std::runtime_error("short read (wrong shape?): " + path);
    }
    return t;
}

// Reorder W from [out][in] to [in][padded_out].
// This is done once at model-load time, not once per inference request.
PackedWeights pack_weights(const Tensor& w, const Tensor& b) {
    if (b.rows != w.rows || b.cols != 1) {
        throw std::runtime_error("pack_weights: bias shape mismatch");
    }

    PackedWeights p;
    p.out_dim = w.rows;
    p.in_dim = w.cols;
    p.stride = (w.rows + 7) / 8 * 8;
    p.values.assign(static_cast<std::size_t>(p.in_dim) * p.stride, 0.0f);
    p.bias.assign(p.stride, 0.0f);

    for (int n = 0; n < p.out_dim; ++n) {
        p.bias[n] = b.data[n];
        for (int k = 0; k < p.in_dim; ++k) {
            p.values[static_cast<std::size_t>(k) * p.stride + n] =
                w.data[static_cast<std::size_t>(n) * p.in_dim + k];
        }
    }
    return p;
}

// -----------------------------------------------------------------------------
// Activation functions
// -----------------------------------------------------------------------------

Tensor relu(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    for (std::size_t i = 0; i < x.data.size(); ++i) {
        y.data[i] = std::max(0.0f, x.data[i]);
    }
    return y;
}

// -----------------------------------------------------------------------------
// GEMM input validation
// -----------------------------------------------------------------------------

void validate_linear_shapes(const Tensor& x, const Tensor& w, const Tensor& b) {
    if (x.cols != w.cols) {
        throw std::runtime_error("linear: input features do not match weight features");
    }
    if (b.rows != w.rows || b.cols != 1) {
        throw std::runtime_error("linear: bias shape mismatch");
    }
}

// -----------------------------------------------------------------------------
// 1. Reference implementation: original dot-product loop with 8 accumulators
// -----------------------------------------------------------------------------

Tensor linear_reference(const Tensor& x, const Tensor& w, const Tensor& b) {
    validate_linear_shapes(x, w, b);

    const int M = x.rows;
    const int N = w.rows;
    const int K = w.cols;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
        float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;

        for (int n = 0; n < N; ++n) {
            const float* wrow = w.data.data() + static_cast<std::size_t>(n) * K;

            // Eight independent accumulators expose instruction-level parallelism.
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            int k = 0;
            for (; k + 7 < K; k += 8) {
                a0 += xrow[k + 0] * wrow[k + 0];
                a1 += xrow[k + 1] * wrow[k + 1];
                a2 += xrow[k + 2] * wrow[k + 2];
                a3 += xrow[k + 3] * wrow[k + 3];
                a4 += xrow[k + 4] * wrow[k + 4];
                a5 += xrow[k + 5] * wrow[k + 5];
                a6 += xrow[k + 6] * wrow[k + 6];
                a7 += xrow[k + 7] * wrow[k + 7];
            }

            float sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            for (; k < K; ++k) {
                sum += xrow[k] * wrow[k];
            }
            yrow[n] = sum + b.data[n];
        }
    }
    return y;
}

// -----------------------------------------------------------------------------
// 2. Basic GEMM: the clearest three-loop implementation
//    C[M,N] = A[M,K] * W[N,K]^T + bias[N]
// -----------------------------------------------------------------------------

Tensor linear_basic_gemm(const Tensor& x, const Tensor& w, const Tensor& b) {
    validate_linear_shapes(x, w, b);

    const int M = x.rows;
    const int N = w.rows;
    const int K = w.cols;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = x.data[static_cast<std::size_t>(m) * K + k];
                const float wv = w.data[static_cast<std::size_t>(n) * K + k];
                sum += xv * wv;
            }
            y.data[static_cast<std::size_t>(m) * N + n] = sum + b.data[n];
        }
    }
    return y;
}

// -----------------------------------------------------------------------------
// 3. Blocked GEMM: split M, N and K into tiles.
//    This version keeps the original W layout and computes dot products.
// -----------------------------------------------------------------------------

Tensor linear_blocked_gemm(const Tensor& x, const Tensor& w, const Tensor& b,
                           int BM = 32, int BN = 32, int BK = 64) {
    validate_linear_shapes(x, w, b);
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::runtime_error("blocked GEMM: tile sizes must be positive");
    }

    const int M = x.rows;
    const int N = w.rows;
    const int K = w.cols;
    Tensor y(M, N);  // Tensor constructor initializes output to zero.

    // Each (ii,jj) pair owns a distinct output tile, so these tiles can be
    // processed independently by OpenMP threads.
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M >= 8)
#endif
    for (int ii = 0; ii < M; ii += BM) {
        for (int jj = 0; jj < N; jj += BN) {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK) {
                const int k_end = std::min(kk + BK, K);

                for (int m = ii; m < i_end; ++m) {
                    const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
                    float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;

                    for (int n = jj; n < j_end; ++n) {
                        const float* wrow = w.data.data() + static_cast<std::size_t>(n) * K;
                        float partial = 0.0f;
                        for (int k = kk; k < k_end; ++k) {
                            partial += xrow[k] * wrow[k];
                        }
                        // A separate partial sum is produced for each K tile.
                        yrow[n] += partial;
                    }
                }
            }

            // Add bias after all K tiles have contributed to this output tile.
            for (int m = ii; m < i_end; ++m) {
                float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n) {
                    yrow[n] += b.data[n];
                }
            }
        }
    }
    return y;
}

// -----------------------------------------------------------------------------
// 4. Packed + blocked GEMM: use WT[k,n] so adjacent output-neuron weights
//    are adjacent in memory. This is an outer-product-style update.
// -----------------------------------------------------------------------------

Tensor linear_packed_gemm(const Tensor& x, const PackedWeights& p,
                          int BM = 32, int BN = 32, int BK = 64) {
    if (x.cols != p.in_dim || p.out_dim <= 0 || p.stride < p.out_dim) {
        throw std::runtime_error("packed GEMM: shape mismatch");
    }
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::runtime_error("packed GEMM: tile sizes must be positive");
    }

    const int M = x.rows;
    const int N = p.out_dim;
    const int K = p.in_dim;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M >= 8)
#endif
    for (int ii = 0; ii < M; ii += BM) {
        for (int jj = 0; jj < N; jj += BN) {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK) {
                const int k_end = std::min(kk + BK, K);

                for (int m = ii; m < i_end; ++m) {
                    const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
                    float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;

                    // Reuse one input value across a run of adjacent output neurons.
                    for (int k = kk; k < k_end; ++k) {
                        const float xv = xrow[k];
                        const float* wtrow = p.values.data() + static_cast<std::size_t>(k) * p.stride;
                        for (int n = jj; n < j_end; ++n) {
                            yrow[n] += xv * wtrow[n];
                        }
                    }
                }
            }

            for (int m = ii; m < i_end; ++m) {
                float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n) {
                    yrow[n] += p.bias[n];
                }
            }
        }
    }
    return y;
}

// -----------------------------------------------------------------------------
// 5. AVX2 + FMA GEMM: one vector holds 8 adjacent output neurons.
//    The packed layout makes WT[k, n:n+8] contiguous and vector-loadable.
// -----------------------------------------------------------------------------

bool avx2_fma_available() {
#if ENGINE_HAS_AVX2_FMA
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return true;
#endif
#else
    return false;
#endif
}

Tensor linear_avx2_fma(const Tensor& x, const PackedWeights& p) {
#if ENGINE_HAS_AVX2_FMA
    if (x.cols != p.in_dim) {
        throw std::runtime_error("AVX2 GEMM: input shape mismatch");
    }

    const int M = x.rows;
    const int N = p.out_dim;
    const int K = p.in_dim;
    const int stride = p.stride;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
        float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;

        for (int n = 0; n < stride; n += 8) {
            __m256 acc = _mm256_setzero_ps();

            // For each feature k, broadcast x[m,k] and multiply it by
            // eight adjacent weights for eight output neurons.
            for (int k = 0; k < K; ++k) {
                const __m256 xv = _mm256_set1_ps(xrow[k]);
                const float* wt = p.values.data() + static_cast<std::size_t>(k) * stride + n;
                const __m256 wv = _mm256_loadu_ps(wt);
                acc = _mm256_fmadd_ps(xv, wv, acc);
            }

            // Bias is also padded to a multiple of eight, so this load is safe.
            const __m256 bv = _mm256_loadu_ps(p.bias.data() + n);
            acc = _mm256_add_ps(acc, bv);

            // The final vector may include padded lanes beyond N.
            if (n + 8 <= N) {
                _mm256_storeu_ps(yrow + n, acc);
            } else {
                alignas(32) float temporary[8];
                _mm256_store_ps(temporary, acc);
                for (int lane = 0; lane < 8 && n + lane < N; ++lane) {
                    yrow[n + lane] = temporary[lane];
                }
            }
        }
    }
    return y;
#else
    (void)x;
    (void)p;
    throw std::runtime_error(
        "AVX2/FMA implementation not compiled in. Build with -mavx2 -mfma or -march=native.");
#endif
}

// -----------------------------------------------------------------------------
// 6. Optional OpenBLAS SGEMM
// -----------------------------------------------------------------------------

#ifdef USE_OPENBLAS
Tensor linear_openblas(const Tensor& x, const Tensor& w, const Tensor& b) {
    validate_linear_shapes(x, w, b);

    const int M = x.rows;
    const int N = w.rows;
    const int K = w.cols;
    Tensor y(M, N);

    // Row-major: X is MxK; W is NxK and is transposed to KxN.
    // C = 1 * X * W^T + 0 * C.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K,
                1.0f,
                x.data.data(), K,
                w.data.data(), K,
                0.0f,
                y.data.data(), N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m) {
        float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            yrow[n] += b.data[n];
        }
    }
    return y;
}
#endif

// -----------------------------------------------------------------------------
// Backend selection and model forward pass
// -----------------------------------------------------------------------------

enum class Backend {
    Reference,
    Basic,
    Blocked,
    Packed,
    Avx2Fma,
    OpenBLAS
};

const char* backend_name(Backend backend) {
    switch (backend) {
        case Backend::Reference: return "reference";
        case Backend::Basic:     return "basic";
        case Backend::Blocked:   return "blocked";
        case Backend::Packed:    return "packed";
        case Backend::Avx2Fma:   return "avx2_fma";
        case Backend::OpenBLAS:  return "openblas";
    }
    return "unknown";
}

Backend parse_backend(const std::string& name) {
    if (name == "reference") return Backend::Reference;
    if (name == "basic") return Backend::Basic;
    if (name == "blocked") return Backend::Blocked;
    if (name == "packed") return Backend::Packed;
    if (name == "avx2" || name == "avx2_fma") return Backend::Avx2Fma;
    if (name == "openblas") return Backend::OpenBLAS;
    throw std::runtime_error("unknown backend: " + name);
}

Tensor run_linear(Backend backend, const Tensor& x, const Layer& layer) {
    switch (backend) {
        case Backend::Reference:
            return linear_reference(x, layer.w, layer.b);
        case Backend::Basic:
            return linear_basic_gemm(x, layer.w, layer.b);
        case Backend::Blocked:
            return linear_blocked_gemm(x, layer.w, layer.b);
        case Backend::Packed:
            return linear_packed_gemm(x, layer.packed);
        case Backend::Avx2Fma:
            if (!avx2_fma_available()) {
                throw std::runtime_error("AVX2/FMA backend is unavailable in this build/CPU");
            }
            return linear_avx2_fma(x, layer.packed);
        case Backend::OpenBLAS:
#ifdef USE_OPENBLAS
            return linear_openblas(x, layer.w, layer.b);
#else
            throw std::runtime_error("OpenBLAS backend not compiled in; rebuild with -DUSE_OPENBLAS -lopenblas");
#endif
    }
    throw std::runtime_error("invalid linear backend");
}

Tensor forward(const std::vector<Layer>& layers, const Tensor& input, Backend backend) {
    Tensor current = input;
    for (const Layer& layer : layers) {
        if (layer.op == "linear") {
            current = run_linear(backend, current, layer);
        } else if (layer.op == "relu") {
            current = relu(current);
        } else {
            throw std::runtime_error("unknown layer operation: " + layer.op);
        }
    }
    return current;
}

// -----------------------------------------------------------------------------
// Manifest loading
// -----------------------------------------------------------------------------

std::vector<Layer> load_model(const std::string& manifest) {
    std::ifstream in(manifest);
    if (!in) {
        throw std::runtime_error("cannot open manifest: " + manifest);
    }

    const std::size_t slash = manifest.find_last_of('/');
    const std::string dir = (slash == std::string::npos)
        ? ""
        : manifest.substr(0, slash + 1);

    std::vector<Layer> layers;
    int current_dim = -1;
    std::string line;

    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string op;
        if (!(iss >> op) || op[0] == '#') {
            continue;
        }

        if (op == "version") {
            continue;
        } else if (op == "input") {
            if (!(iss >> current_dim) || current_dim <= 0) {
                throw std::runtime_error("invalid input dimension in manifest");
            }
        } else if (op == "linear") {
            std::string weight_file;
            std::string bias_file;
            int out_dim = 0;
            int in_dim = 0;
            if (!(iss >> weight_file >> bias_file >> out_dim >> in_dim)) {
                throw std::runtime_error("malformed linear entry in manifest");
            }
            if (in_dim != current_dim) {
                throw std::runtime_error("linear: input dimension mismatch in manifest");
            }

            Layer layer;
            layer.op = "linear";
            layer.w = load_f32(dir + weight_file, out_dim, in_dim);
            layer.b = load_f32(dir + bias_file, out_dim, 1);
            layer.packed = pack_weights(layer.w, layer.b);
            layers.push_back(std::move(layer));
            current_dim = out_dim;
        } else if (op == "relu") {
            Layer layer;
            layer.op = "relu";
            layers.push_back(std::move(layer));
        } else {
            throw std::runtime_error("unknown manifest op: " + op);
        }
    }

    if (layers.empty()) {
        throw std::runtime_error("manifest has no layers");
    }
    return layers;
}

// -----------------------------------------------------------------------------
// Correctness helpers
// -----------------------------------------------------------------------------

float max_abs_diff(const Tensor& a, const Tensor& b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        throw std::runtime_error("max_abs_diff: tensor shape mismatch");
    }
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        worst = std::max(worst, std::fabs(a.data[i] - b.data[i]));
    }
    return worst;
}

int matching_argmax_rows(const Tensor& a, const Tensor& b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        throw std::runtime_error("matching_argmax_rows: tensor shape mismatch");
    }
    int matches = 0;
    for (int r = 0; r < a.rows; ++r) {
        int a_best = 0;
        int b_best = 0;
        for (int c = 1; c < a.cols; ++c) {
            if (a.at(r, c) > a.at(r, a_best)) a_best = c;
            if (b.at(r, c) > b.at(r, b_best)) b_best = c;
        }
        matches += (a_best == b_best);
    }
    return matches;
}

// -----------------------------------------------------------------------------
// Benchmark utilities
// -----------------------------------------------------------------------------

volatile float g_bench_sink = 0.0f;

struct BenchRng {
    std::uint32_t state;
    explicit BenchRng(std::uint32_t seed) : state(seed) {}

    float next() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    }
};

void touch_output(const Tensor& t) {
    for (std::size_t i = 0; i < t.data.size(); i += 97) {
        g_bench_sink = g_bench_sink + t.data[i];
    }
}

double linear_flops_per_image(const std::vector<Layer>& layers) {
    double total = 0.0;
    for (const Layer& layer : layers) {
        if (layer.op == "linear") {
            total += 2.0 * layer.w.rows * layer.w.cols;
        }
    }
    return total;
}

std::vector<Backend> available_backends() {
    std::vector<Backend> result = {
        Backend::Reference,
        Backend::Basic,
        Backend::Blocked,
        Backend::Packed
    };
    if (avx2_fma_available()) {
        result.push_back(Backend::Avx2Fma);
    }
#ifdef USE_OPENBLAS
    result.push_back(Backend::OpenBLAS);
#endif
    return result;
}

void run_bench(const std::string& manifest) {
    // Loading and pre-packing weights happen before benchmark timing.
    const std::vector<Layer> layers = load_model(manifest);

    int input_dim = -1;
    for (const Layer& layer : layers) {
        if (layer.op == "linear") {
            input_dim = layer.w.cols;
            break;
        }
    }
    if (input_dim <= 0) {
        throw std::runtime_error("cannot determine model input dimension");
    }

    std::string dir = manifest;
    const std::size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? "" : dir.substr(0, slash + 1);
    const std::filesystem::path csv_dir = std::filesystem::path(dir) / "csv";
    std::filesystem::create_directories(csv_dir);
    const std::string csv_path = (csv_dir / "gemm_bench.csv").string();
    std::ofstream csv(csv_path);
    if (!csv) {
        throw std::runtime_error("cannot write benchmark CSV: " + csv_path);
    }
    csv << "batch,backend,best_ms,images_per_sec,gflops,max_abs_diff\n";

    const int batches[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    const std::vector<Backend> backends = available_backends();
    const double flops_per_image = linear_flops_per_image(layers);

    std::cout << "Benchmarking full model forward pass (linear-layer FLOPs only)\n";
    std::cout << "Weight packing is excluded from timing; packed weights are prepared at model load.\n";
#ifdef _OPENMP
    std::cout << "OpenMP max threads: " << omp_get_max_threads() << "\n";
#else
    std::cout << "OpenMP: disabled\n";
#endif
    std::cout << "AVX2/FMA: " << (avx2_fma_available() ? "available" : "not available in this build/CPU") << "\n";
#ifdef USE_OPENBLAS
    std::cout << "OpenBLAS: enabled\n";
#else
    std::cout << "OpenBLAS: not compiled in (optional)\n";
#endif

    std::cout << std::left << std::setw(8) << "batch"
              << std::setw(14) << "backend"
              << std::right << std::setw(12) << "best_ms"
              << std::setw(16) << "images/sec"
              << std::setw(12) << "GFLOP/s"
              << std::setw(14) << "max_diff" << "\n";

    for (int batch : batches) {
        Tensor input(batch, input_dim);
        BenchRng rng(0x12345678u + static_cast<std::uint32_t>(batch));
        for (float& value : input.data) {
            value = rng.next();
        }

        // Use the original implementation as the per-batch comparison reference.
        const Tensor reference_output = forward(layers, input, Backend::Reference);

        for (Backend backend : backends) {
            // Correctness is checked outside the timed region.
            const Tensor candidate_output = forward(layers, input, backend);
            const float diff = max_abs_diff(candidate_output, reference_output);

            // Warm up allocations, caches, and worker threads.
            for (int warmup = 0; warmup < 3; ++warmup) {
                const Tensor output = forward(layers, input, backend);
                touch_output(output);
            }

            // Report the best of 10 runs, matching the earlier benchmark style.
            double best_ms = std::numeric_limits<double>::infinity();
            for (int run = 0; run < 10; ++run) {
                const auto start = std::chrono::steady_clock::now();
                const Tensor output = forward(layers, input, backend);
                const auto stop = std::chrono::steady_clock::now();
                touch_output(output);  // Consume output after stop; not timed.

                const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
                best_ms = std::min(best_ms, ms);
            }

            const double images_per_sec = static_cast<double>(batch) * 1000.0 / best_ms;
            const double gflops = (flops_per_image * batch) / (best_ms * 1.0e6);

            csv << batch << ',' << backend_name(backend) << ','
                << std::fixed << std::setprecision(6) << best_ms << ','
                << std::setprecision(3) << images_per_sec << ','
                << std::setprecision(3) << gflops << ','
                << std::scientific << std::setprecision(4) << diff << '\n';

            std::cout << std::left << std::setw(8) << batch
                      << std::setw(14) << backend_name(backend)
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(12) << best_ms
                      << std::setw(16) << std::setprecision(1) << images_per_sec
                      << std::setw(12) << std::setprecision(2) << gflops
                      << std::setw(14) << std::scientific << std::setprecision(2) << diff
                      << '\n';
        }
    }

    std::cout << "Wrote benchmark results to: " << csv_path << '\n';
}

// -----------------------------------------------------------------------------
// Reference-vs-PyTorch correctness run
// -----------------------------------------------------------------------------

void run_correctness(const std::string& manifest,
                     const std::string& reference_dir,
                     Backend backend) {
    const std::vector<Layer> layers = load_model(manifest);
    const std::string ref_dir = reference_dir.empty() || reference_dir.back() == '/'
        ? reference_dir
        : reference_dir + "/";

    const Tensor x = load_f32(ref_dir + "x1000.bin", 1000, 784);
    const Tensor expected = load_f32(ref_dir + "logits1000.bin", 1000, 10);
    const Tensor got = forward(layers, x, backend);

    const float diff = max_abs_diff(got, expected);
    const int argmax_matches = matching_argmax_rows(got, expected);

    std::cout << "Backend: " << backend_name(backend) << '\n';
    std::cout << "max |diff| vs PyTorch: " << std::scientific << diff << '\n';
    std::cout << "argmax matches: " << argmax_matches << "/" << expected.rows << '\n';
    std::cout << "Tolerance: 1e-4\n";

    if (diff >= 1.0e-4f) {
        std::cerr << "WARNING: max difference exceeds 1e-4\n";
        throw std::runtime_error("numerical parity check failed");
    }
}

void print_usage(const char* program) {
    std::cerr
        << "Usage:\n"
        << "  " << program << " <manifest> <reference_dir> [backend]\n"
        << "  " << program << " bench <manifest>\n\n"
        << "Backends: reference, basic, blocked, packed, avx2_fma, openblas\n"
        << "Default backend: reference\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "bench") {
            run_bench(argv[2]);
            return 0;
        }

        if (argc == 3 || argc == 4) {
            const std::string manifest = argv[1];
            const std::string reference_dir = argv[2];
            const Backend backend = (argc == 4)
                ? parse_backend(argv[3])
                : Backend::Reference;
            run_correctness(manifest, reference_dir, backend);
            return 0;
        }

        print_usage(argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
