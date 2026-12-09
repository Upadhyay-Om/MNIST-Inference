// Simplified learning version of the MNIST inference engine.
//
// It keeps the same model and manifest, but shows four linear-layer
// implementations side by side:
//
//   1. naive   - the clearest three-loop version
//   2. fast    - eight independent accumulators (used by engine.cpp)
//   3. blocked - cache-tiled dot product
//   4. packed  - weights packed to (K,N) + blocked outer product
//
// Build: cmake --build build
// Run:   ./cpp/engine_learning model/model.txt model/ref
//
// It checks parity for every kernel and benchmarks batch 1, 32, and 1024.
// No OpenMP, no AVX2 intrinsics, no OpenBLAS, no CSV.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

struct Layer {
    std::string op;             // "linear" or "relu"
    Tensor w;                   // linear: (out, in)
    Tensor b;                   // linear: (out, 1)
    std::vector<float> packed;  // linear: W transposed to (in, out)
};

Tensor load_f32(const std::string& path, int rows, int cols) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open: " + path);

    Tensor t(rows, cols);
    const std::streamsize bytes =
        static_cast<std::streamsize>(t.data.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(t.data.data()), bytes);
    if (in.gcount() != bytes) {
        throw std::runtime_error("short read (wrong shape?): " + path);
    }
    return t;
}

void pack_weights(Layer& layer) {
    const int out = layer.w.rows;
    const int in = layer.w.cols;
    layer.packed.assign(static_cast<std::size_t>(in) * out, 0.0f);

    for (int n = 0; n < out; ++n) {
        for (int k = 0; k < in; ++k) {
            layer.packed[static_cast<std::size_t>(k) * out + n] =
                layer.w.data[static_cast<std::size_t>(n) * in + k];
        }
    }
}

std::vector<Layer> load_model(const std::string& manifest) {
    std::ifstream in(manifest);
    if (!in) throw std::runtime_error("cannot open manifest: " + manifest);

    const std::size_t slash = manifest.find_last_of('/');
    const std::string dir =
        (slash == std::string::npos) ? "" : manifest.substr(0, slash + 1);

    std::vector<Layer> layers;
    int current_dim = -1;
    std::string line;

    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string op;
        if (!(iss >> op) || op[0] == '#') continue;

        if (op == "version") {
            continue;
        } else if (op == "input") {
            iss >> current_dim;
        } else if (op == "relu") {
            Layer layer;
            layer.op = "relu";
            layers.push_back(std::move(layer));
        } else if (op == "linear") {
            std::string wf, bf;
            int out = 0, in_dim = 0;
            iss >> wf >> bf >> out >> in_dim;
            if (in_dim != current_dim) {
                throw std::runtime_error("linear: input dimension mismatch");
            }

            Layer layer;
            layer.op = "linear";
            layer.w = load_f32(dir + wf, out, in_dim);
            layer.b = load_f32(dir + bf, out, 1);
            pack_weights(layer);
            layers.push_back(std::move(layer));
            current_dim = out;
        } else {
            throw std::runtime_error("unknown manifest op: " + op);
        }
    }

    if (layers.empty()) throw std::runtime_error("manifest has no layers");
    return layers;
}

Tensor relu(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    for (std::size_t i = 0; i < x.data.size(); ++i) {
        y.data[i] = std::max(0.0f, x.data[i]);
    }
    return y;
}

// 1. The clearest version: one dot product per output element.
Tensor linear_naive(const Tensor& x, const Layer& layer) {
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

    for (int m = 0; m < M; ++m) {
        const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
        float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wrow =
                layer.w.data.data() + static_cast<std::size_t>(n) * K;
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += xrow[k] * wrow[k];
            }
            yrow[n] = sum + layer.b.data[n];
        }
    }
    return y;
}

// 2. Eight independent sums keep the CPU pipeline busy.
Tensor linear_fast(const Tensor& x, const Layer& layer) {
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

    for (int m = 0; m < M; ++m) {
        const float* xrow = x.data.data() + static_cast<std::size_t>(m) * K;
        float* yrow = y.data.data() + static_cast<std::size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wrow =
                layer.w.data.data() + static_cast<std::size_t>(n) * K;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float a4 = 0, a5 = 0, a6 = 0, a7 = 0;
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
            for (; k < K; ++k) sum += xrow[k] * wrow[k];
            yrow[n] = sum + layer.b.data[n];
        }
    }
    return y;
}

// 3. Cache blocking: process BM x BN output tiles, BK input features at a time.
Tensor linear_blocked(const Tensor& x, const Layer& layer) {
    constexpr int BM = 32, BN = 32, BK = 64;
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

    for (int ii = 0; ii < M; ii += BM) {
        for (int jj = 0; jj < N; jj += BN) {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK) {
                const int k_end = std::min(kk + BK, K);
                for (int m = ii; m < i_end; ++m) {
                    const float* xrow =
                        x.data.data() + static_cast<std::size_t>(m) * K;
                    float* yrow =
                        y.data.data() + static_cast<std::size_t>(m) * N;
                    for (int n = jj; n < j_end; ++n) {
                        const float* wrow =
                            layer.w.data.data() + static_cast<std::size_t>(n) * K;
                        float partial = 0.0f;
                        for (int k = kk; k < k_end; ++k) {
                            partial += xrow[k] * wrow[k];
                        }
                        yrow[n] += partial;
                    }
                }
            }

            for (int m = ii; m < i_end; ++m) {
                float* yrow =
                    y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n) yrow[n] += layer.b.data[n];
            }
        }
    }
    return y;
}

// 4. Pack W as (K,N) once, then use the outer-product form:
//    C[m,:] += x[m,k] * WT[k,:]
Tensor linear_packed(const Tensor& x, const Layer& layer) {
    constexpr int BM = 32, BN = 32, BK = 64;
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

    for (int ii = 0; ii < M; ii += BM) {
        for (int jj = 0; jj < N; jj += BN) {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK) {
                const int k_end = std::min(kk + BK, K);
                for (int m = ii; m < i_end; ++m) {
                    const float* xrow =
                        x.data.data() + static_cast<std::size_t>(m) * K;
                    float* yrow =
                        y.data.data() + static_cast<std::size_t>(m) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const float xv = xrow[k];
                        const float* wrow =
                            layer.packed.data() + static_cast<std::size_t>(k) * N;
                        for (int n = jj; n < j_end; ++n) {
                            yrow[n] += xv * wrow[n];
                        }
                    }
                }
            }

            for (int m = ii; m < i_end; ++m) {
                float* yrow =
                    y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n) yrow[n] += layer.b.data[n];
            }
        }
    }
    return y;
}

using LinearFn = Tensor (*)(const Tensor&, const Layer&);

Tensor forward(const std::vector<Layer>& layers, const Tensor& input,
               LinearFn linear) {
    Tensor current = input;
    for (const Layer& layer : layers) {
        if (layer.op == "linear") {
            current = linear(current, layer);
        } else {
            current = relu(current);
        }
    }
    return current;
}

float max_abs_diff(const Tensor& a, const Tensor& b) {
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        worst = std::max(worst, std::fabs(a.data[i] - b.data[i]));
    }
    return worst;
}

int argmax_matches(const Tensor& a, const Tensor& b) {
    int matches = 0;
    for (int r = 0; r < a.rows; ++r) {
        int ab = 0, bb = 0;
        for (int c = 1; c < a.cols; ++c) {
            if (a.at(r, c) > a.at(r, ab)) ab = c;
            if (b.at(r, c) > b.at(r, bb)) bb = c;
        }
        matches += (ab == bb);
    }
    return matches;
}

volatile float g_sink = 0.0f;

struct BenchRng {
    std::uint32_t state;
    explicit BenchRng(std::uint32_t seed) : state(seed) {}
    float next() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    }
};

void touch(const Tensor& t) {
    for (std::size_t i = 0; i < t.data.size(); i += 97) {
        g_sink = g_sink + t.data[i];
    }
}

double bench_ms(const std::vector<Layer>& layers, const Tensor& input,
                LinearFn linear) {
    for (int i = 0; i < 3; ++i) {
        const Tensor out = forward(layers, input, linear);
        touch(out);
    }

    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 10; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const Tensor out = forward(layers, input, linear);
        const auto stop = std::chrono::steady_clock::now();
        touch(out);
        const double ms =
            std::chrono::duration<double, std::milli>(stop - start).count();
        best = std::min(best, ms);
    }
    return best;
}

double flops_per_image(const std::vector<Layer>& layers) {
    double total = 0.0;
    for (const Layer& layer : layers) {
        if (layer.op == "linear") {
            total += 2.0 * layer.w.rows * layer.w.cols;
        }
    }
    return total;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: " << argv[0]
                      << " <manifest> <reference_dir>\n";
            return 2;
        }

        const std::vector<Layer> layers = load_model(argv[1]);
        std::string ref_dir = argv[2];
        if (!ref_dir.empty() && ref_dir.back() != '/') ref_dir += '/';

        const Tensor x1000 = load_f32(ref_dir + "x1000.bin", 1000, 784);
        const Tensor expected = load_f32(ref_dir + "logits1000.bin", 1000, 10);

        struct Kernel {
            const char* name;
            LinearFn fn;
        };
        const Kernel kernels[] = {
            {"naive", linear_naive},
            {"fast", linear_fast},
            {"blocked", linear_blocked},
            {"packed", linear_packed},
        };

        std::cout << "Parity on 1000 reference images\n";
        std::cout << std::left << std::setw(10) << "kernel"
                  << std::right << std::setw(14) << "max_diff"
                  << std::setw(14) << "argmax\n";

        for (const Kernel& kernel : kernels) {
            const Tensor got = forward(layers, x1000, kernel.fn);
            const float diff = max_abs_diff(got, expected);
            const int matches = argmax_matches(got, expected);
            std::cout << std::left << std::setw(10) << kernel.name
                      << std::right << std::scientific << std::setprecision(2)
                      << std::setw(14) << diff
                      << std::defaultfloat << std::setw(10) << matches
                      << "/1000\n";
        }

        std::cout << "\nBenchmark (full forward)\n";
        std::cout << std::left << std::setw(10) << "batch"
                  << std::setw(10) << "kernel"
                  << std::right << std::setw(12) << "best_ms"
                  << std::setw(12) << "GFLOP/s\n";

        const int batches[] = {1, 32, 1024};
        const double flops = flops_per_image(layers);

        for (int batch : batches) {
            Tensor input(batch, 784);
            BenchRng rng(0x12345678u + static_cast<std::uint32_t>(batch));
            for (float& value : input.data) value = rng.next();

            for (const Kernel& kernel : kernels) {
                const double ms = bench_ms(layers, input, kernel.fn);
                const double gflops = flops * batch / (ms * 1e6);
                std::cout << std::left << std::setw(10) << batch
                          << std::setw(10) << kernel.name
                          << std::right << std::fixed << std::setprecision(3)
                          << std::setw(12) << ms
                          << std::setw(12) << std::setprecision(1) << gflops
                          << "\n";
            }
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
