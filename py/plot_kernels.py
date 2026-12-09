import csv
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib is not installed. Run: pip install matplotlib")

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
TORCH_CSV = MODEL_DIR / "csv" / "bench_torch.csv"

KERNELS = ["naive", "fast", "blocked", "packed"]
COLORS = {
    "naive": "tab:gray",
    "fast": "tab:blue",
    "blocked": "tab:orange",
    "packed": "tab:green",
}
MARKERS = {
    "naive": "o",
    "fast": "s",
    "blocked": "^",
    "packed": "D",
}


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


def kernel_columns(
    rows: list[dict[str, str]], name: str
) -> tuple[list[int], list[float]]:
    pairs = sorted(
        (int(row["batch"]), float(row["best_ms"]))
        for row in rows
        if row["kernel"] == name
    )
    return [x for x, _ in pairs], [y for _, y in pairs]


def plot(
    kernel_csv: Path,
    torch_rows: list[dict[str, str]],
    torch_column: str,
    title: str,
    out_path: Path,
    producer: str,
) -> None:
    kernel_rows = read_csv(
        kernel_csv,
        ["threads", "batch", "kernel", "best_ms"],
        producer,
    )
    torch_batch, torch_ms = columns(torch_rows, "batch", torch_column)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in KERNELS:
        x, y = kernel_columns(kernel_rows, name)
        if x:
            ax.plot(x, y, marker=MARKERS[name], color=COLORS[name], label=name)

    ax.plot(
        torch_batch,
        torch_ms,
        marker="x",
        linestyle="--",
        color="black",
        label="PyTorch",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("latency per forward (ms)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    if not TORCH_CSV.is_file():
        raise SystemExit(
            "missing model/csv/bench_torch.csv; run: python py/bench_torch.py"
        )

    torch_rows = read_csv(
        TORCH_CSV,
        ["batch", "default_ms", "one_thread_ms"],
        "python py/bench_torch.py",
    )

    one_t = MODEL_DIR / "csv" / "kernels_1t.csv"
    if one_t.is_file():
        plot(
            one_t,
            torch_rows,
            "one_thread_ms",
            "Kernel latency — 1 thread vs PyTorch 1 thread",
            MODEL_DIR / "images" / "kernels_1t.png",
            "OMP_NUM_THREADS=1 ./cpp/engine kernels model/model.txt model/ref",
        )
    else:
        print(f"skip {one_t}: not found")

    six_t = MODEL_DIR / "csv" / "kernels_6t.csv"
    if six_t.is_file():
        plot(
            six_t,
            torch_rows,
            "default_ms",
            "Kernel latency — 6 threads vs PyTorch default",
            MODEL_DIR / "images" / "kernels_6t.png",
            "OMP_NUM_THREADS=6 ./cpp/engine kernels model/model.txt model/ref",
        )
    else:
        print(f"skip {six_t}: not found")


if __name__ == "__main__":
    main()
