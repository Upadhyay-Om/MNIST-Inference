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

struct Layer
{
    std::string op;            // "linear" or "relu"
    Tensor w, b;               // linear: w (out,in), b (out,1)
    std::vector<float> packed; // linear: W transposed to (in,out)
};

// Raw little-endian float32, no header; size must match rows*cols.
Tensor load_f32(const std::string& path, int rows, int cols) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open: " + path);
    
    Tensor t(rows, cols);
    
    in.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
    
    if (!in) throw std::runtime_error("short read (wrong shape?): " + path);
    return t;
}

// Pack W from (out, in) to (in, out), so the inner loop over outputs
// reads contiguous memory. This is done once at model-load time.
void pack_weights(Layer &layer)
{
    const int out = layer.w.rows;
    const int in = layer.w.cols;
    layer.packed.assign(static_cast<std::size_t>(in) * out, 0.0f);
    for (int n = 0; n < out; ++n)
        for (int k = 0; k < in; ++k)
            layer.packed[static_cast<std::size_t>(k) * out + n] =
                layer.w.data[static_cast<std::size_t>(n) * in + k];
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

// Linear: y = x * w^T + b, with w (out, in) and b (out, 1).
// Eight independent sums keep the CPU pipeline busy. This is the default
// engine kernel.
Tensor linear_fast(const Tensor &x, const Layer &layer)
{
    const Tensor &w = layer.w;
    const Tensor &b = layer.b;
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
            // Eight independent sums keep the CPU pipeline busy.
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

// Clearest version: one dot product per output element.
Tensor linear_naive(const Tensor &x, const Layer &layer)
{
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (int m = 0; m < M; ++m)
    {
        const float *xrow = x.data.data() + static_cast<std::size_t>(m) * K;

        float *yrow = y.data.data() + static_cast<std::size_t>(m) * N;
        for (int n = 0; n < N; ++n)
        {

            const float *wrow = layer.w.data.data() + static_cast<std::size_t>(n) * K;

            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += xrow[k] * wrow[k];

            yrow[n] = sum + layer.b.data[n];
        }
    }
    return y;
}

// Cache-tiled dot product: BM x BN output tile, BK inputs at a time.
Tensor linear_blocked(const Tensor &x, const Layer &layer)
{
    constexpr int BM = 32, BN = 32, BK = 64;
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M >= 8)
#endif
    for (int ii = 0; ii < M; ii += BM)
    {
        for (int jj = 0; jj < N; jj += BN)
        {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK)
            {
                const int k_end = std::min(kk + BK, K);
                for (int m = ii; m < i_end; ++m)
                {
                    const float *xrow =
                        x.data.data() + static_cast<std::size_t>(m) * K;
                    float *yrow =
                        y.data.data() + static_cast<std::size_t>(m) * N;
                    for (int n = jj; n < j_end; ++n)
                    {
                        const float *wrow =
                            layer.w.data.data() + static_cast<std::size_t>(n) * K;
                        float partial = 0.0f;
                        for (int k = kk; k < k_end; ++k)
                            partial += xrow[k] * wrow[k];
                        yrow[n] += partial;
                    }
                }
            }

            for (int m = ii; m < i_end; ++m)
            {
                float *yrow = y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n)
                    yrow[n] += layer.b.data[n];
            }
        }
    }
    return y;
}

// Packed weights: C[m,:] += x[m,k] * WT[k,:], with WT contiguous in n.
Tensor linear_packed(const Tensor &x, const Layer &layer)
{
    constexpr int BM = 32, BN = 32, BK = 64;
    const int M = x.rows;
    const int N = layer.w.rows;
    const int K = x.cols;
    Tensor y(M, N);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M >= 8)
#endif
    for (int ii = 0; ii < M; ii += BM)
    {
        for (int jj = 0; jj < N; jj += BN)
        {
            const int i_end = std::min(ii + BM, M);
            const int j_end = std::min(jj + BN, N);

            for (int kk = 0; kk < K; kk += BK)
            {
                const int k_end = std::min(kk + BK, K);
                for (int m = ii; m < i_end; ++m)
                {
                    const float *xrow =
                        x.data.data() + static_cast<std::size_t>(m) * K;
                    float *yrow =
                        y.data.data() + static_cast<std::size_t>(m) * N;
                    for (int k = kk; k < k_end; ++k)
                    {
                        const float xv = xrow[k];
                        const float *wrow =
                            layer.packed.data() + static_cast<std::size_t>(k) * N;
                        for (int n = jj; n < j_end; ++n)
                            yrow[n] += xv * wrow[n];
                    }
                }
            }

            for (int m = ii; m < i_end; ++m)
            {
                float *yrow = y.data.data() + static_cast<std::size_t>(m) * N;
                for (int n = jj; n < j_end; ++n)
                    yrow[n] += layer.b.data[n];
            }
        }
    }
    return y;
}

void linear_gemm(const float *A, const float *W, const float *bias, float *C)
{
    const int M = 1024; // Batch size
    const int N = 256;  // Output neurons
    const int K = 784;  // Input features

    for (int i = 0; i < M; i++)
    {

        const float *a = A + i * K;

        for (int j = 0; j < N; j++)
        {

            const float *w = W + j * K;

            float sum = 0.0f;

            for (int k = 0; k < K; k++)
            {
                sum += a[k] * w[k];
            }

            C[i * N + j] = sum + bias[j];
        }
    }
}

// Softmax per row; subtract max for numerical stability.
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

// LayerNorm per row: (x - mean) / sqrt(var + eps) * gamma + beta.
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

// GELU (exact): 0.5 * x * (1 + erf(x / sqrt(2))).
Tensor gelu(const Tensor& x) {
    Tensor y(x.rows, x.cols);
    for (size_t i = 0; i < x.data.size(); ++i) {
        float v = x.data[i];
        y.data[i] = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
    }
    return y;
}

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
            Layer layer;
            layer.op = "linear";
            layer.w = load_f32(dir + wf, out, in_dim);
            layer.b = load_f32(dir + bf, out, 1);
            pack_weights(layer);
            layers.push_back(std::move(layer));
            dim = out;
        } else if (op == "relu") {
            Layer layer;
            layer.op = "relu";
            layers.push_back(std::move(layer));
        } else {
            throw std::runtime_error("unknown manifest op: " + op);
        }
    }
    if (layers.empty()) throw std::runtime_error("manifest has no layers");
    return layers;
}

using LinearFn = Tensor (*)(const Tensor &, const Layer &);

Tensor forward(const std::vector<Layer> &layers, const Tensor &x,
               LinearFn linear)
{
    Tensor cur = x;
    for (const Layer& l : layers)
        cur = (l.op == "linear") ? linear(cur, l) : relu(cur);
    return cur;
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

// Consumed by touch_output() so the compiler can't discard inference work.
volatile float g_bench_sink = 0.0f;

// Small deterministic RNG; same seed = same inputs.
struct BenchRng {
    std::uint32_t state;
    explicit BenchRng(std::uint32_t seed) : state(seed) {}
    float next() {
        // linear congruential generator (LCG)
        // LCG: X = (1664525 * X + 1013904223) mod 2^32.
        state = state * 1664525u + 1013904223u;
        // Top 24 bits scaled by 2^-24 give a float in [0, 1).
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    }
};

// Read a sample of outputs so the forward pass can't be optimized away.
void touch_output(const Tensor& t) {
    // 97 is arbitrary; any stride works, we just need to read some outputs.
    for (std::size_t i = 0; i < t.data.size(); i += 97)
        g_bench_sink = g_bench_sink + t.data[i];
}

float max_abs_diff(const Tensor &a, const Tensor &b)
{
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.data.size(); ++i)
        worst = std::max(worst, std::fabs(a.data[i] - b.data[i]));
    return worst;
}

int argmax_matches(const Tensor &a, const Tensor &b)
{
    int matches = 0;
    for (int r = 0; r < a.rows; ++r)
    {
        int ab = 0, bb = 0;
        for (int c = 1; c < a.cols; ++c)
        {
            if (a.at(r, c) > a.at(r, ab))
                ab = c;
            if (b.at(r, c) > b.at(r, bb))
                bb = c;
        }
        matches += (ab == bb);
    }
    return matches;
}

double time_forward(const std::vector<Layer> &layers, const Tensor &input,
                    LinearFn linear)
{
    for (int i = 0; i < 3; ++i)
    {
        const Tensor out = forward(layers, input, linear);
        touch_output(out);
    }

    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 10; ++i)
    {
        const auto start = std::chrono::steady_clock::now();
        const Tensor out = forward(layers, input, linear);
        const auto stop = std::chrono::steady_clock::now();
        touch_output(out);
        const double ms =
            std::chrono::duration<double, std::milli>(stop - start).count();
        if (ms < best)
            best = ms;
    }
    return best;
}

double flops_per_image(const std::vector<Layer> &layers)
{
    double total = 0.0;
    for (const Layer &layer : layers)
        if (layer.op == "linear")
            total += 2.0 * layer.w.rows * layer.w.cols;
    return total;
}

void run_bench(const std::string& manifest) {
    const std::vector<Layer> layers = load_model(manifest); // load before timing

    // Write next to the manifest: bench.csv, or bench_1t.csv for one thread.
    std::string dir = manifest;
    const std::size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? std::string() : dir.substr(0, slash + 1);
    const std::filesystem::path csv_dir = std::filesystem::path(dir) / "csv";
    std::filesystem::create_directories(csv_dir);

    std::string csv_name = "bench.csv";
#ifdef _OPENMP
    // OMP_NUM_THREADS=1 -> bench_1t.csv, so the plot gets a 1-thread curve.
    if (omp_get_max_threads() == 1) csv_name = "bench_1t.csv";
#endif
    const std::string csv_path = (csv_dir / csv_name).string();

    std::ofstream csv(csv_path);
    if (!csv) throw std::runtime_error("cannot write benchmark CSV: " + csv_path);
    csv << "batch,best_ms,images_per_sec\n";

    const int batches[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    std::cout << "batch   best_ms     images/sec\n";

    for (int batch : batches) {
        // Synthetic input: batch images, 28x28 = 784 floats each.
        Tensor input(batch, 784);
        BenchRng rng(0x12345678u + static_cast<std::uint32_t>(batch));
        for (float& value : input.data) value = rng.next();

        const double best_ms = time_forward(layers, input, linear_fast);

        // Throughput = images / seconds = batch * 1000 / ms.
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

void run_kernels(const std::string &manifest, const std::string &reference_dir)
{
    const std::vector<Layer> layers = load_model(manifest);
    std::string ref = reference_dir;
    if (!ref.empty() && ref.back() != '/')
        ref += '/';

    const Tensor x1000 = load_f32(ref + "x1000.bin", 1000, 784);
    const Tensor expected = load_f32(ref + "logits1000.bin", 1000, 10);

    std::string dir = manifest;
    const std::size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? std::string() : dir.substr(0, slash + 1);
    const std::filesystem::path csv_dir = std::filesystem::path(dir) / "csv";
    std::filesystem::create_directories(csv_dir);

#ifdef _OPENMP
    const int threads = omp_get_max_threads();
#else
    const int threads = 1;
#endif
    const std::string csv_path =
        (csv_dir / ("kernels_" + std::to_string(threads) + "t.csv")).string();
    std::ofstream csv(csv_path);
    if (!csv) throw std::runtime_error("cannot write kernel CSV: " + csv_path);
    csv << "threads,batch,kernel,best_ms,gflops,max_diff,argmax_matches\n";

    struct Kernel
    {
        const char *name;
        LinearFn fn;
    };
    const Kernel kernels[] = {
        {"naive", linear_naive},
        {"fast", linear_fast},
        {"blocked", linear_blocked},
        {"packed", linear_packed},
    };

#ifdef _OPENMP
    std::cout << "OpenMP threads: " << threads << "\n";
#else
    std::cout << "OpenMP: disabled\n";
#endif

    std::cout << "Parity on 1000 reference images\n";
    std::cout << std::left << std::setw(10) << "kernel"
              << std::right << std::setw(14) << "max_diff"
              << std::setw(14) << "argmax\n";

    std::vector<float> diffs;
    std::vector<int> argmax_counts;
    for (const Kernel &kernel : kernels)
    {
        const Tensor got = forward(layers, x1000, kernel.fn);
        const float diff = max_abs_diff(got, expected);
        const int matches = argmax_matches(got, expected);
        diffs.push_back(diff);
        argmax_counts.push_back(matches);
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

    const int batches[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    const double flops = flops_per_image(layers);

    for (int batch : batches)
    {
        Tensor input(batch, 784);
        BenchRng rng(0x12345678u + static_cast<std::uint32_t>(batch));
        for (float &value : input.data)
            value = rng.next();

        const std::size_t kernel_count = sizeof(kernels) / sizeof(kernels[0]);
        for (std::size_t i = 0; i < kernel_count; ++i)
        {
            const Kernel &kernel = kernels[i];
            const double ms = time_forward(layers, input, kernel.fn);
            const double gflops = flops * batch / (ms * 1e6);

            csv << threads << ',' << batch << ',' << kernel.name << ','
                << std::fixed << std::setprecision(6) << ms << ','
                << std::setprecision(1) << gflops << ','
                << std::scientific << std::setprecision(4) << diffs[i] << ','
                << argmax_counts[i] << '\n';

            std::cout << std::left << std::setw(10) << batch
                      << std::setw(10) << kernel.name
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(12) << ms
                      << std::setw(12) << std::setprecision(1) << gflops
                      << "\n";
        }
    }

    std::cout << "wrote " << csv_path << "\n";
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "bench") {
            run_bench(argv[2]);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "kernels")
        {
            run_kernels(argv[2], argv[3]);
            return 0;
        }
        if (argc != 3) {
            std::cerr << "usage: " << argv[0] << " <manifest> <ref_dir>\n"
                      << "       " << argv[0] << " bench <manifest>\n"
                      << "       " << argv[0] << " kernels <manifest> <ref_dir>\n";
            return 2;
        }
        const std::string ref = std::string(argv[2]) + "/";
        const std::vector<Layer> layers = load_model(argv[1]);
        const Tensor x = load_f32(ref + "x1000.bin", 1000, 784);
        const Tensor expected = load_f32(ref + "logits1000.bin", 1000, 10);
        const Tensor got = forward(layers, x, linear_fast);

        const float max_diff = max_abs_diff(got, expected);
        const int same_argmax = argmax_matches(got, expected);
        std::cout << "max |diff| vs pytorch: " << max_diff << "\n";
        std::cout << "argmax matches: " << same_argmax << "/1000\n";
        return max_diff < 1e-4f ? 0 : 1; // parity tolerance
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
