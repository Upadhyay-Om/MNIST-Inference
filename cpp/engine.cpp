#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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
    
    for (int m = 0; m < x.rows; ++m)
        for (int o = 0; o < w.rows; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < w.cols; ++i) acc += x.at(m, i) * w.at(o, i); // core matmul term (basically w*x)
            y.at(m, o) = acc + b.at(o, 0); // (does +b)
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

}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: " << argv[0] << " <manifest> <ref_dir>\n";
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
