# Mini MNIST Inference Engine

A small C++17 MLP inference engine with a Python/PyTorch training pipeline. `py/train.py` trains a 784→256→128→10 MLP on MNIST, exports raw weights and reference logits, and the C++ engine runs the forward pass and checks numerical parity against PyTorch.

## Project Structure

- `py/train.py` — trains the MLP and exports weights, manifest, and reference data
- `py/plot_train.py` — plots loss/accuracy curves from `model/train_metrics.csv`
- `py/export.py` — optional quick export of an untrained random model
- `cpp/engine.cpp` — C++ inference engine (forward pass + parity check)
- `model/` — exported weights (`*.bin`) and `model.txt` manifest
- `model/ref/` — reference inputs/logits/labels for validation
- `CMakeLists.txt` — build and `parity_check` test config

## Model

3-layer MLP trained on MNIST:

`784 -> 256 -> ReLU -> 128 -> ReLU -> 10`

![Training loss and test accuracy](model/train_curves.png)

## Usage

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Train and export

```bash
python py/train.py
```

This writes `model/*.bin`, `model/model.txt`, `model/ref/*`, and `model/train_metrics.csv`.

If you only need a quick untrained model, run `python py/export.py` instead.

### 3. Plot training curves

```bash
python py/plot_train.py
```

Writes `model/train_curves.png`.

### 4. Build the C++ engine

```bash
cmake -S . -B build
cmake --build build
```

### 5. Run parity check

```bash
./cpp/engine model/model.txt model/ref
# or
ctest --test-dir build -V
```

The engine reports max absolute logit difference vs PyTorch and argmax match count. It exits successfully when max diff is below `1e-4`.
