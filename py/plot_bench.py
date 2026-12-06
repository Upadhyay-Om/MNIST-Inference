"""Plot C++ vs PyTorch benchmark results.

Reads model/bench.csv (from ./cpp/engine bench model/model.txt),
model/bench_1t.csv (from OMP_NUM_THREADS=1 ./cpp/engine bench model/model.txt),
and model/bench_torch.csv (from python py/bench_torch.py), then writes
model/bench_latency.png and model/bench_throughput.png.

Run: python py/plot_bench.py
"""

import csv
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    raise SystemExit("matplotlib is not installed. Run: pip install matplotlib")

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
CPP_CSV = MODEL_DIR / "bench.csv"
CPP_1T_CSV = MODEL_DIR / "bench_1t.csv"
TORCH_CSV = MODEL_DIR / "bench_torch.csv"
LATENCY_PNG = MODEL_DIR / "bench_latency.png"
THROUGHPUT_PNG = MODEL_DIR / "bench_throughput.png"


def read_csv(path: Path, required: list[str], producer: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"missing {path}; run: {producer}")

    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = [
            {key.strip(): value.strip() for key, value in row.items()}
            for row in reader
        ]

    if not rows:
        raise SystemExit(f"{path} has no rows; run: {producer}")

    missing = [name for name in required if name not in rows[0]]
    if missing:
        raise SystemExit(f"{path} missing columns {missing}; run: {producer}")
    return rows


def columns(
    rows: list[dict[str, str]], x_key: str, y_key: str
) -> tuple[list[float], list[float]]:
    pairs = sorted((float(row[x_key]), float(row[y_key])) for row in rows)
    return [x for x, _ in pairs], [y for _, y in pairs]


def main() -> None:
    cpp_rows = read_csv(
        CPP_CSV,
        ["batch", "best_ms", "images_per_sec"],
        "./cpp/engine bench model/model.txt",
    )
    torch_rows = read_csv(
        TORCH_CSV,
        ["batch", "default_ms", "one_thread_ms", "default_img_s", "one_thread_img_s"],
        "python py/bench_torch.py",
    )

    cpp_batch, cpp_ms = columns(cpp_rows, "batch", "best_ms")
    _, cpp_img_s = columns(cpp_rows, "batch", "images_per_sec")

    if CPP_1T_CSV.is_file():
        cpp_1t_rows = read_csv(
            CPP_1T_CSV,
            ["batch", "best_ms", "images_per_sec"],
            "OMP_NUM_THREADS=1 ./cpp/engine bench model/model.txt",
        )
        cpp_1t_batch, cpp_1t_ms = columns(cpp_1t_rows, "batch", "best_ms")
        _, cpp_1t_img_s = columns(cpp_1t_rows, "batch", "images_per_sec")
    else:
        cpp_1t_batch = cpp_1t_ms = cpp_1t_img_s = None

    torch_batch, torch_default_ms = columns(torch_rows, "batch", "default_ms")
    _, torch_one_ms = columns(torch_rows, "batch", "one_thread_ms")
    _, torch_default_img_s = columns(torch_rows, "batch", "default_img_s")
    _, torch_one_img_s = columns(torch_rows, "batch", "one_thread_img_s")

    # Latency: lower is better.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(cpp_batch, cpp_ms, marker="o", label="C++ engine (default, 12 threads)")
    if cpp_1t_batch is not None:
        ax.plot(
            cpp_1t_batch,
            cpp_1t_ms,
            marker="^",
            linestyle="--",
            color="tab:blue",
            label="C++ engine (1 thread)",
        )
    ax.plot(
        torch_batch,
        torch_default_ms,
        marker="s",
        label="PyTorch (default, 6 threads)",
    )
    ax.plot(
        torch_batch,
        torch_one_ms,
        marker="^",
        linestyle="--",
        color="tab:orange",
        label="PyTorch (1 thread)",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("latency per forward (ms)")
    ax.set_title("MLP inference latency vs batch size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LATENCY_PNG, dpi=150)
    plt.close(fig)

    # Throughput: higher is better.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(cpp_batch, cpp_img_s, marker="o", label="C++ engine (default, 12 threads)")
    if cpp_1t_batch is not None:
        ax.plot(
            cpp_1t_batch,
            cpp_1t_img_s,
            marker="^",
            linestyle="--",
            color="tab:blue",
            label="C++ engine (1 thread)",
        )
    ax.plot(
        torch_batch,
        torch_default_img_s,
        marker="s",
        label="PyTorch (default, 6 threads)",
    )
    ax.plot(
        torch_batch,
        torch_one_img_s,
        marker="^",
        linestyle="--",
        color="tab:orange",
        label="PyTorch (1 thread)",
    )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (images/sec)")
    ax.set_title("MLP inference throughput vs batch size")
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k")
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(THROUGHPUT_PNG, dpi=150)
    plt.close(fig)

    print(f"wrote {LATENCY_PNG}")
    print(f"wrote {THROUGHPUT_PNG}")
    print()
    print("peak throughput:")
    print(f"  C++ engine:            {max(cpp_img_s):.0f} img/s")
    if cpp_1t_img_s is not None:
        print(f"  C++ engine (1 thread): {max(cpp_1t_img_s):.0f} img/s")
    print(f"  PyTorch default:       {max(torch_default_img_s):.0f} img/s")
    print(f"  PyTorch 1 thread:      {max(torch_one_img_s):.0f} img/s")


if __name__ == "__main__":
    main()
