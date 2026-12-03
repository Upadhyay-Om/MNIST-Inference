# Mini MNIST Inference Engine

A small, dependency-free C++17 MLP inference engine with a Python export pipeline. The Python script creates a fixed-random MNIST model, exports weights/reference data, and the C++ engine runs the forward pass and checks numerical parity against PyTorch logits.

## Project Structure

- `py/export.py` — exports model weights, manifest, and MNIST reference data
- `cpp/engine.cpp` — C++ inference engine (forward pass + parity check)
- `model/` — exported weights (`*.bin`) and `model.txt` manifest
- `model/ref/` — reference inputs/logits/labels for validation
- `CMakeLists.txt` — build and `parity_check` test config

## Model

3-layer MLP (randomly initialized, `torch.manual_seed(0)`, not trained):

`784 -> 256 -> ReLU -> 128 -> ReLU -> 10`

## Usage

### 1. Export model and reference data

```bash
python py/export.py
```

### 2. Build the C++ engine

```bash
cmake -S . -B build
cmake --build build
```

### 3. Run parity check

```bash
./cpp/engine model/model.txt model/ref
# or
ctest --test-dir build -V
```

The engine reports max absolute logit difference vs PyTorch and argmax match count. It exits successfully when max diff is below `1e-4`.
