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

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Tensor: row-major 2D float32 matrix, element (r,c) at data[r * cols + c].
struct Tensor {
    int rows = 0, cols = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(int r, int c) : rows(r), cols(c), data((size_t)r * c) {}

    float& at(int r, int c) { return data[(size_t)r * cols + c]; }
    float at(int r, int c) const { return data[(size_t)r * cols + c]; }
};

// Loads raw little-endian float32 data with no header; file size must match rows*cols.
Tensor load_f32(const std::string& path, int rows, int cols) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open: " + path);
    
    Tensor t(rows, cols);
    
    in.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
    
    if (!in) throw std::runtime_error("short read (wrong shape?): " + path);
    return t;
}

// ReLU: y_i = max(0, x_i)
Tensor relu(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    
    for (size_t i = 0; i < x.data.size(); ++i) {
        y.data[i] = std::max(0.0f, x.data[i]);
    }

    return y;
}

// Add: y_i = a_i + b_i
Tensor add(const Tensor& a, const Tensor& b) {
    if (a.rows != b.rows || a.cols != b.cols) throw std::runtime_error("add: shape mismatch");
    
    Tensor y(a.rows, a.cols);
    
    for (size_t i = 0; i < a.data.size(); ++i) y.data[i] = a.data[i] + b.data[i];
    
    return y;
}

// Embedding: y[r, :] = w[indices[r], :]
Tensor embedding(const Tensor& w, const std::vector<int>& indices) {
    Tensor y((int)indices.size(), w.cols);
    
    for (size_t r = 0; r < indices.size(); ++r) {
        if (indices[r] < 0 || indices[r] >= w.rows) throw std::runtime_error("embedding: index out of range");
        for (int c = 0; c < w.cols; ++c) y.at((int)r, c) = w.at(indices[r], c);
    }
    return y;
}

// Linear: y[m, o] = sum_i x[m, i] * w[o, i] + b[o]  (X * W^T + b)
// w shape is (out, in), b shape is (out, 1).
Tensor linear(const Tensor& x, const Tensor& w, const Tensor& b) {
    if (x.cols != w.cols || b.rows != w.rows) throw std::runtime_error("linear: shape mismatch");

    Tensor y(x.rows, w.rows);
    const int in_dim = w.cols;
    const int out_dim = w.rows;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (x.rows >= 8)
#endif
    for (int m = 0; m < x.rows; ++m) {
        const float* xrow = &x.data[(size_t)m * in_dim];
        for (int o = 0; o < out_dim; ++o) {
            const float* wrow = &w.data[(size_t)o * in_dim];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            int i = 0;
            for (; i + 7 < in_dim; i += 8) {
                a0 += xrow[i + 0] * wrow[i + 0];
                a1 += xrow[i + 1] * wrow[i + 1];
                a2 += xrow[i + 2] * wrow[i + 2];
                a3 += xrow[i + 3] * wrow[i + 3];
                a4 += xrow[i + 4] * wrow[i + 4];
                a5 += xrow[i + 5] * wrow[i + 5];
                a6 += xrow[i + 6] * wrow[i + 6];
                a7 += xrow[i + 7] * wrow[i + 7];
            }
            float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            for (; i < in_dim; ++i) acc += xrow[i] * wrow[i];
            y.data[(size_t)m * out_dim + o] = acc + b.data[o];
        }
    }
    return y;
}

// Softmax per row: y_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
// max subtraction is important for numerical stability.
Tensor softmax(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    
    for (int r = 0; r < x.rows; ++r) {
        float mx = x.at(r, 0);
        for (int c = 1; c < x.cols; ++c) mx = std::max(mx, x.at(r, c));
        float sum = 0.0f;

        for (int c = 0; c < x.cols; ++c) {
            y.at(r, c) = std::exp(x.at(r, c) - mx); 
            sum += y.at(r, c);
        }

        for (int c = 0; c < x.cols; ++c) y.at(r, c) /= sum;
    }
    return y;
}

// LayerNorm per row: y_i = (x_i - mean) / sqrt(variance + epsilon) * gamma_i + beta_i
// mean/variance are computed over the row; epsilon prevents divide-by-zero.
Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps) {
    Tensor y(x.rows, x.cols);
    
    const float n = (float)x.cols;
    
    for (int r = 0; r < x.rows; ++r) {
        float mean = 0.0f;
        for (int c = 0; c < x.cols; ++c)mean += x.at(r, c);
        mean /= n;
        float var = 0.0f;
        for (int c = 0; c < x.cols; ++c) {
            float d = x.at(r, c) - mean;
            var += d * d;
        }
        var /= n;
        float rstd = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < x.cols; ++c)
            y.at(r, c) = (x.at(r, c) - mean) * rstd * gamma.at(c, 0) + beta.at(c, 0);
    }
    return y;
}

// GELU (exact): y_i = 0.5 * x_i * (1 + erf(x_i / sqrt(2)))
// erf is the Gauss error function; 1/sqrt(2) scales x for that formula.
Tensor gelu(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    for (size_t i = 0; i < x.data.size(); ++i) {
        float v = x.data[i];
        y.data[i] = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
    }
    return y;
}

struct Layer {
    std::string op;  // "linear" or "relu" in v1 manifest
    Tensor w, b;
};

// Loads manifest; resolves weight paths relative to manifest directory.
std::vector<Layer> load_model(const std::string& manifest) {
    std::ifstream in(manifest);
    if (!in) throw std::runtime_error("cannot open manifest: " + manifest);

    const size_t slash = manifest.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "" : manifest.substr(0, slash + 1);

    std::vector<Layer> layers;
    int dim = -1;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string op;
        if (!(iss >> op) || op[0] == '#') continue;

        if (op == "version") {
        } else if (op == "input") {
            iss >> dim;
        } else if (op == "linear") {
            std::string wf, bf;
            int out, in_dim;
            iss >> wf >> bf >> out >> in_dim;
            if (in_dim != dim) throw std::runtime_error("linear: input dim mismatch");
            layers.push_back({"linear", load_f32(dir + wf, out, in_dim), load_f32(dir + bf, out, 1)});
            dim = out;
        } else if (op == "relu") {
            layers.push_back({"relu", {}, {}});
        } else {
            throw std::runtime_error("unknown manifest op: " + op);
        }
    }
    if (layers.empty()) throw std::runtime_error("manifest has no layers");
    return layers;
}

Tensor forward(const std::vector<Layer>& layers, const Tensor& x) {
    Tensor cur = x;
    for (const Layer& l : layers)
        cur = (l.op == "linear") ? linear(cur, l.w, l.b) : relu(cur);
    return cur;
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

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

void run_bench(const std::string& manifest) {
    const std::vector<Layer> layers = load_model(manifest);

    std::string dir = manifest;
    const std::size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? std::string() : dir.substr(0, slash + 1);
    std::string csv_name = "bench.csv";
#ifdef _OPENMP
    if (omp_get_max_threads() == 1) csv_name = "bench_1t.csv";
#endif
    const std::string csv_path = dir + csv_name;

    std::ofstream csv(csv_path);
    if (!csv) throw std::runtime_error("cannot write benchmark CSV: " + csv_path);
    csv << "batch,best_ms,images_per_sec\n";

    const int batches[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    std::cout << "batch   best_ms     images/sec\n";
    for (int batch : batches) {
        Tensor input(batch, 784);
        BenchRng rng(0x12345678u + static_cast<std::uint32_t>(batch));
        for (float& value : input.data) value = rng.next();

        for (int i = 0; i < 3; ++i) {
            const Tensor out = forward(layers, input);
            touch_output(out);
        }

        double best_ms = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 10; ++i) {
            const auto start = std::chrono::steady_clock::now();
            const Tensor out = forward(layers, input);
            const auto stop = std::chrono::steady_clock::now();
            touch_output(out);
            const double ms =
                std::chrono::duration<double, std::milli>(stop - start).count();
            if (ms < best_ms) best_ms = ms;
        }

        const double images_per_sec = static_cast<double>(batch) * 1000.0 / best_ms;
        csv << batch << "," << std::fixed << std::setprecision(6) << best_ms << ","
            << images_per_sec << "\n";
        std::cout << std::left << std::setw(8) << batch << std::setw(12)
                  << std::fixed << std::setprecision(6) << best_ms
                  << images_per_sec << "\n";
    }

#ifdef _OPENMP
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";
#else
    std::cout << "OpenMP: disabled\n";
#endif
    std::cout << "wrote " << csv_path << "\n";
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "bench") {
            run_bench(argv[2]);
            return 0;
        }
        if (argc != 3) {
            std::cerr << "usage: " << argv[0] << " <manifest> <ref_dir>\n"
                      << "       " << argv[0] << " bench <manifest>\n";
            return 2;
        }
        const std::string ref = std::string(argv[2]) + "/";
        const std::vector<Layer> layers = load_model(argv[1]);
        const Tensor x = load_f32(ref + "x1000.bin", 1000, 784);
        const Tensor expected = load_f32(ref + "logits1000.bin", 1000, 10);
        const Tensor got = forward(layers, x);

        float max_diff = 0.0f;
        int same_argmax = 0;
        for (int r = 0; r < 1000; ++r) {
            int a = 0, b = 0;
            for (int c = 0; c < 10; ++c) {
                max_diff = std::max(max_diff, std::fabs(got.at(r, c) - expected.at(r, c)));
                if (got.at(r, c) > got.at(r, a)) a = c;
                if (expected.at(r, c) > expected.at(r, b)) b = c;
            }
            same_argmax += (a == b);
        }
        std::cout << "max |diff| vs pytorch: " << max_diff << "\n";
        std::cout << "argmax matches: " << same_argmax << "/1000\n";
        return max_diff < 1e-4f ? 0 : 1; // parity tolerance
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
