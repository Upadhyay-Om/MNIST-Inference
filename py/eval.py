import json
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
REF_DIR = MODEL_DIR / "ref"
ENGINE = ROOT / "cpp" / "engine"
RESULTS_PATH = MODEL_DIR / "eval_results.json"

BATCH_SIZES = [1, 32, 1000]
WARMUP = 5
RUNS = 20


def load_bin(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    """Read raw little-endian float32 data (same format the C++ engine reads)."""
    buf = bytearray(path.read_bytes())
    return torch.frombuffer(buf, dtype=torch.float32).reshape(shape).clone()


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


required = [
    MODEL_DIR / "model.txt",
    REF_DIR / "x1000.bin",
    REF_DIR / "logits1000.bin",
    REF_DIR / "labels1000.txt",
]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit("missing " + ", ".join(missing) + "\nrun: python py/train.py")

# Rebuild the same architecture and load the exported weights from disk.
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

# Full test-set accuracy.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
test_ds = torchvision.datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)
test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)

correct = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.view(xb.size(0), -1)
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
accuracy = correct / len(test_ds)

# Export parity: reloaded weights should reproduce the exported logits.
x1000 = load_bin(REF_DIR / "x1000.bin", (1000, 784))
ref_logits = load_bin(REF_DIR / "logits1000.bin", (1000, 10))
labels = torch.tensor([int(v) for v in (REF_DIR / "labels1000.txt").read_text().split()])

with torch.no_grad():
    logits = model(x1000)

diff = (logits - ref_logits).abs()
export_parity = {
    "max_abs_diff": diff.max().item(),
    "mean_abs_diff": diff.mean().item(),
    "argmax_matches": int((logits.argmax(1) == ref_logits.argmax(1)).sum()),
    "total": 1000,
    "accuracy_on_ref": float((logits.argmax(1) == labels).float().mean()),
}


def run_cpp() -> dict:
    if not ENGINE.is_file():
        return {"skipped": "cpp/engine not built; run: cmake --build build"}

    start = time.perf_counter()
    proc = subprocess.run(
        [str(ENGINE), str(MODEL_DIR / "model.txt"), str(REF_DIR)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    seconds = time.perf_counter() - start
    out = proc.stdout + proc.stderr

    m_diff = re.search(r"max \|diff\| vs pytorch:\s*([0-9eE.+-]+)", out)
    m_match = re.search(r"argmax matches:\s*(\d+)/1000", out)
    return {
        "max_abs_diff": float(m_diff.group(1)) if m_diff else None,
        "argmax_matches": int(m_match.group(1)) if m_match else None,
        "exit_code": proc.returncode,
        "seconds_1000_images": seconds,
        "output": out.strip(),
    }


cpp = run_cpp()

# Latency: pin PyTorch to one thread to match the single-threaded C++ engine.
torch.set_num_threads(1)
latency_ms = {}
with torch.no_grad():
    for bs in BATCH_SIZES:
        x = x1000[:bs]
        for _ in range(WARMUP):
            model(x)
        times = []
        for _ in range(RUNS):
            start = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - start) * 1000.0)
        times.sort()
        latency_ms[str(bs)] = times[len(times) // 2]

results = {
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "commit": git_commit(),
    "cpu": cpu_name(),
    "torch_version": torch.__version__,
    "torch_threads": torch.get_num_threads(),
    "accuracy": {"correct": correct, "total": len(test_ds), "value": accuracy},
    "export_parity": export_parity,
    "cpp_parity": cpp,
    "latency_ms_pytorch": latency_ms,
}
RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

print()
print("| Metric | Value |")
print("|---|---|")
print(f"| Test accuracy | {accuracy:.2%} ({correct}/{len(test_ds)}) |")
print(f"| Ref-set accuracy | {export_parity['accuracy_on_ref']:.2%} |")
print(f"| Export max abs diff | {export_parity['max_abs_diff']:.3e} |")
print(f"| Export mean abs diff | {export_parity['mean_abs_diff']:.3e} |")
print(f"| Export argmax matches | {export_parity['argmax_matches']}/1000 |")

if "skipped" in cpp:
    print(f"| C++ parity | skipped ({cpp['skipped']}) |")
else:
    if cpp["max_abs_diff"] is not None:
        print(f"| C++ max abs diff | {cpp['max_abs_diff']:.3e} |")
    if cpp["argmax_matches"] is not None:
        print(f"| C++ argmax matches | {cpp['argmax_matches']}/1000 |")
    print(f"| C++ CLI time, 1000 images | {cpp['seconds_1000_images']:.3f} s |")

for bs, ms in latency_ms.items():
    print(f"| PyTorch latency, batch {bs} | {ms:.3f} ms |")

print()
print(f"wrote {RESULTS_PATH}")
