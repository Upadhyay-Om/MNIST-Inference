import os
from pathlib import Path

import torch
from torch import nn
import torchvision
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
REF_DIR = MODEL_DIR / "ref"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
model.eval()

def save_tensor(tensor,filename):
    tensor = tensor.detach().cpu().contiguous()
    tensor.numpy().tofile(filename)
    print(f"Saved: {filename.name}")

layers = [0,2,4]

for i, layer in enumerate(layers, start=1):
    save_tensor(model[layer].weight, MODEL_DIR / f"w{i}.bin")
    save_tensor(model[layer].bias, MODEL_DIR / f"b{i}.bin")


architecthure = """
version 1
input 784
linear w1.bin b1.bin 256 784
relu
linear w2.bin b2.bin 128 256
relu
linear w3.bin b3.bin 10 128
"""

(MODEL_DIR / "model.txt").write_text(architecthure.strip() + "\n")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

mnist = torchvision.datasets.MNIST(
    root=ROOT / "data",
    train=False,
    download=True,
    transform=transform
)

images = torch.stack([mnist[i][0] for i in range(1000)])
labels = torch.tensor([mnist[i][1] for i in range(1000)])

x = images.reshape(1000, 784)

with torch.no_grad():
    logits = model(x)

save_tensor(x, REF_DIR / "x1000.bin")
save_tensor(logits, REF_DIR / "logits1000.bin")

(REF_DIR / "labels1000.txt").write_text(
    "\n".join(map(str, labels.tolist())) + "\n"
)


predictions = logits.argmax(dim=1)

correct = (predictions == labels).sum().item()
accuracy = correct / 1000

print(f"Accuracy: {accuracy:.4f} ({correct}/1000)")
print("Export completed!")
