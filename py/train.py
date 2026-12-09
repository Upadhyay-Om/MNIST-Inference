import csv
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
CSV_DIR = MODEL_DIR / "csv"

EPOCHS = 5           # full passes over the training set
BATCH_SIZE = 128     # images per weight update
LR = 1e-3            # learning rate

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)  # same init and batch order every run

transform = transforms.Compose([
    transforms.ToTensor(),                          # PIL image -> tensor, scaled to [0, 1]
    transforms.Normalize((0.1307,), (0.3081,)),     # MNIST mean/std: (x - mean) / std
])

train_ds = torchvision.datasets.MNIST(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)
test_ds = torchvision.datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,                                   # new batch order each epoch
    generator=torch.Generator().manual_seed(0),     # reproducible shuffle
)
test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),                           
)

loss_fn = nn.CrossEntropyLoss()                     # loss fn: compares logits with true digit
opt = torch.optim.Adam(model.parameters(), lr=LR)   # optimizer: updates weights from gradients


def evaluate() -> float:
    """Full test-set accuracy."""
    model.eval()                                    # inference mode (freezes training behavior)
    correct = 0
    with torch.no_grad():                           # no gradients needed for evaluation
        for xb, yb in test_loader:
            xb = xb.view(xb.size(0), -1)            # flatten 28x28 -> 784
            correct += (model(xb).argmax(dim=1) == yb).sum().item()  # count correct guesses
    return correct / len(test_ds)                   # accuracy in [0, 1]


metrics = []
for epoch in range(1, EPOCHS + 1):
    model.train()                                   # training mode
    total_loss = 0.0
    seen = 0
    for xb, yb in train_loader:                     # xb: images, yb: labels
        xb = xb.view(xb.size(0), -1)                # flatten 28x28 -> 784
        opt.zero_grad()                             # clear gradients from last step
        loss = loss_fn(model(xb), yb)               # forward pass + compute loss
        loss.backward()                             # backprop: compute gradients
        opt.step()                                  # update weights
        total_loss += loss.item() * xb.size(0)      # weight batch loss by its size
        seen += xb.size(0)                          # count images seen so far

    avg_loss = total_loss / seen                    # average loss per image this epoch
    accuracy = evaluate()                           # check test accuracy after the epoch
    metrics.append(
        {"epoch": epoch, "train_loss": avg_loss, "test_accuracy": accuracy}
    )
    print(f"epoch {epoch}/{EPOCHS}  loss={avg_loss:.4f}  test_accuracy={accuracy:.4f}")

with (CSV_DIR / "train_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "test_accuracy"])
    writer.writeheader()
    writer.writerows(metrics)


def save_tensor(tensor: torch.Tensor, path: Path) -> None:
    """Write raw little-endian float32, as read by cpp/engine.cpp."""
    tensor.detach().cpu().contiguous().numpy().tofile(path)


model.eval()
linear_layers = [0, 2, 4]                         
for i, layer in enumerate(linear_layers, start=1):
    save_tensor(model[layer].weight, MODEL_DIR / f"w{i}.bin")
    save_tensor(model[layer].bias, MODEL_DIR / f"b{i}.bin")

(MODEL_DIR / "model.txt").write_text(
    """version 1
input 784
linear w1.bin b1.bin 256 784
relu
linear w2.bin b2.bin 128 256
relu
linear w3.bin b3.bin 10 128
"""
)

# Reference data: first 1000 test images and the model's logits.
images = torch.stack([test_ds[i][0] for i in range(1000)])
labels = torch.tensor([test_ds[i][1] for i in range(1000)])
x1000 = images.reshape(1000, 784)                   # (1000, 784) input matrix

with torch.no_grad():
    logits1000 = model(x1000)                       # raw logits, no softmax

save_tensor(x1000, REF_DIR / "x1000.bin")
save_tensor(logits1000, REF_DIR / "logits1000.bin")
(REF_DIR / "labels1000.txt").write_text(
    "\n".join(str(label) for label in labels.tolist()) + "\n"
)

print(f"final test accuracy: {metrics[-1]['test_accuracy']:.4f}")
print(f"wrote {CSV_DIR / 'train_metrics.csv'}")
print("exported model weights, model.txt, and model/ref/*")
print("run: ./cpp/engine model/model.txt model/ref")
