# Roadmap — MNIST Inference Engine

## You are here

- [x] Train the 784 → 256 → 128 → 10 MLP on MNIST
- [x] 97.75% test accuracy (9775/10000)
- [x] Export raw float32 weights, manifest, and reference logits
- [x] C++ forward pass with `linear` + `relu`
- [x] Parity check vs PyTorch: `4.29e-06` max diff, 1000/1000 argmax
- [x] Benchmark mode for batch sizes 1–1024
- [x] 8-accumulator matmul + OpenMP
- [x] `py/eval.py`, `py/bench_torch.py`, `py/plot_bench.py`
- [x] CTest: `parity_check` + `bench`
- [ ] Blocked GEMM
- [ ] Operator tests
- [ ] Transformer ops
- [ ] Publish

## Next 3 actions

1. Add a standalone GEMM benchmark mode inside `cpp/engine.cpp` with naive, `ikj`, and blocked versions.
2. Tune block sizes and integrate the blocked path for `batch >= 8`.
3. Re-run parity, eval, benchmark, and plots.

## Phase 1 — Finish the performance story (2–3 days)

- [ ] Add a standalone GEMM benchmark mode in `cpp/engine.cpp`
  - [ ] Naive `ijk`
  - [ ] `ikj`
  - [ ] Cache-blocked `ikj`
- [ ] Validate all versions against a reference
- [ ] Benchmark with warmup + best-of-10
- [ ] Sweep `BM, BN, BK ∈ {16, 32, 64, 128}`
- [ ] Integrate the best block size into `linear`
- [ ] Use blocked GEMM for `batch >= 8`
- [ ] Keep the current GEMV path for `batch < 8`
- [ ] Optional: fuse bias + ReLU
- [ ] Optional: reuse two buffers instead of allocating per layer
- [ ] Re-run `ctest --test-dir build -V`
- [ ] Re-run `python py/eval.py`
- [ ] Re-run `./cpp/engine bench model/model.txt`
- [ ] Re-run `OMP_NUM_THREADS=1 ./cpp/engine bench model/model.txt`
- [ ] Regenerate `py/bench_torch.py` + `py/plot_bench.py`

**Done when:** batch 1024 is under ~2.5 ms, parity is under `1e-4`, and both tests pass.

## Phase 2 — Turn it into a real mini-engine (3–5 days)

- [ ] Add `softmax` to the manifest/forward
- [ ] Add `layernorm` to the manifest/forward
- [ ] Add `gelu` to the manifest/forward
- [ ] Add `embedding` to the manifest/forward
- [ ] Add `add` to the manifest/forward
- [ ] Export operator reference cases from PyTorch to `model/tests/`
- [ ] Add `./cpp/engine test model/tests.txt`
- [ ] Add operator tests to CTest
- [ ] Add clear errors for missing files, bad shapes, unknown ops

**Done when:** `ctest` runs parity + operator tests + bench, all pass.

## Phase 3 — Package and document (1–2 days)

- [ ] README quickstart: install → train → build → test → bench
- [ ] Add an architecture diagram
- [ ] Add the results table
- [ ] Add latency/throughput graphs
- [ ] Add a "What I learned" section
- [ ] Clean generated build artifacts
- [ ] Verify a fresh clone reproduces the numbers
- [ ] Tag `v0.1-mnist-engine`

## Phase 4 — Publish (1 day)

- [ ] X post with accuracy, parity, latency, and the graph
- [ ] Short write-up / blog
- [ ] Reply to feedback and link the repo

## Phase 5 — Bridge to LLM inference (2–4 weeks)

- [ ] Implement a tiny GPT forward in C++
- [ ] Add KV cache
- [ ] Add greedy sampling, then temperature/top-k/top-p
- [ ] Run Qwen 0.6B
- [ ] Compare tokens/sec with `llama.cpp`

## Definition of done

- [ ] 97%+ accuracy
- [ ] `<1e-4` parity, 1000/1000 argmax
- [ ] Batch 1 faster than PyTorch
- [ ] Batch 1024 within ~2x
- [ ] 3+ CTest tests
- [ ] Reproducible from a fresh clone
- [ ] Published with graphs

## Reading list

- Transformer internals: *Build a Large Language Model (From Scratch)* — Sebastian Raschka
- LLM inference: *LLM Inference Illustrated* — Ted Kyi
- Minimal C inference: `llama2.c` — Andrej Karpathy
- CPU performance: *Performance Analysis and Tuning on Modern CPUs* — Denis Bakhvalov
