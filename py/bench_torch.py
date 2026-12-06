"""PyTorch CPU baseline for the 784 -> 256 -> 128 -> 10 MLP.

Loads the same raw float32 weights as the C++ engine, benchmarks the same
batch sizes, and writes model/bench_torch.csv.

Run: python py/bench_torch.py
"""

import csv
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
OUT_CSV = MODEL_DIR / "bench_torch.csv"

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
WARMUP = 3
RUNS = 10


def load_bin(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    """Read raw little-endian float32 data exported by py/train.py."""
    buf = bytearray(path.read_bytes())
    return torch.frombuffer(buf, dtype=torch.float32).reshape(shape).clone()


def build_model() -> nn.Sequential:
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    model.load_state_dict({
        "0.weight": load_bin(MODEL_DIR / "w1.bin", (256, 784)),
        "0.bias": load_bin(MODEL_DIR / "b1.bin", (256,)),
        "2.weight": load_bin(MODEL_DIR / "w2.bin", (128, 256)),
        "2.bias": load_bin(MODEL_DIR / "b2.bin", (128,)),
        "4.weight": load_bin(MODEL_DIR / "w3.bin", (10, 128)),
        "4.bias": load_bin(MODEL_DIR / "b3.bin", (10,)),
    })
    model.eval()
    return model


def time_forward(model: nn.Sequential, x: torch.Tensor) -> float:
    """Best-of-N wall-clock milliseconds for one forward pass."""
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)

        best_ms = float("inf")
        for _ in range(RUNS):
            start = time.perf_counter()
            model(x)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            best_ms = min(best_ms, elapsed_ms)

    return best_ms


def sweep(model: nn.Sequential) -> list[float]:
    results = []
    for batch in BATCH_SIZES:
        x = torch.randn(batch, 784)
        results.append(time_forward(model, x))
    return results


def images_per_sec(batch: int, ms: float) -> float:
    return batch * 1000.0 / ms


def main() -> None:
    model = build_model()
    default_threads = torch.get_num_threads()
    print(f"torch {torch.__version__}")
    print(f"default threads: {default_threads}")

    print(f"benchmarking with {default_threads} threads...")
    default_ms = sweep(model)

    print("benchmarking with 1 thread...")
    torch.set_num_threads(1)
    one_thread_ms = sweep(model)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "batch",
            "default_ms",
            "one_thread_ms",
            "default_img_s",
            "one_thread_img_s",
        ])
        for batch, d_ms, o_ms in zip(BATCH_SIZES, default_ms, one_thread_ms):
            writer.writerow([
                batch,
                f"{d_ms:.6f}",
                f"{o_ms:.6f}",
                f"{images_per_sec(batch, d_ms):.1f}",
                f"{images_per_sec(batch, o_ms):.1f}",
            ])

    print(f"{'batch':>6}  {'default_ms':>10}  {'1thread_ms':>10}")
    for batch, d_ms, o_ms in zip(BATCH_SIZES, default_ms, one_thread_ms):
        print(f"{batch:>6}  {d_ms:>10.6f}  {o_ms:>10.6f}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
