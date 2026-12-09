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
CSV_PATH = MODEL_DIR / "csv" / "train_metrics.csv"
OUT_PATH = MODEL_DIR / "images" / "train_curves.png"

if not CSV_PATH.is_file():
    raise SystemExit(f"missing {CSV_PATH}; run: python py/train.py first")

with CSV_PATH.open(newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit(f"{CSV_PATH} has no rows; re-run: python py/train.py")

epochs = [int(row["epoch"]) for row in rows]
losses = [float(row["train_loss"]) for row in rows]
accuracies = [float(row["test_accuracy"]) for row in rows]

fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

ax_loss.plot(epochs, losses, marker="o")
ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("loss")
ax_loss.set_title("Training loss")
ax_loss.grid(True, alpha=0.3)

ax_acc.plot(epochs, accuracies, marker="o", color="tab:green")
ax_acc.set_xlabel("epoch")
ax_acc.set_ylabel("accuracy")
ax_acc.set_title("Test accuracy")
ax_acc.set_ylim(0, 1)
ax_acc.grid(True, alpha=0.3)

fig.tight_layout()
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, dpi=150)
print(f"wrote {OUT_PATH}")
