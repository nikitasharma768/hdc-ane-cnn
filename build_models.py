"""
build_models.py

Trains a CNN and an HDC classifier on one dataset, then converts both to
Core ML (one model per batch size) and exports the test set, so the benchmark
app can run HDC and CNN in exactly the same way.

Usage:
    python build_models.py --dataset digits
    python build_models.py --dataset mnist
    python build_models.py --dataset cifar10
    python build_models.py --dataset cifar100

Output (one folder per dataset, copy the whole folder to the device):
    Datasets/<dataset>/
        meta.json            dataset info + PyTorch accuracies for checking
        test_X.f32           test inputs, float32, N x F, row-major
        test_y.i32           test labels, int32, N
        CNN/CNN_Batch<b>_Inference.mlpackage   b = 2 ... 2048
        HDC/HDC_Batch<b>_Inference.mlpackage

Both models take the same input: a flattened image (N x F float32, pixels
scaled to 0-1). Any normalization happens inside each model.

HDC follows Sri's HDCMultipleInference.py: random +/-1 encoding matrix,
thresholded hypervectors, one-pass class hypervectors, binarized, and
similarity = hv @ class_hvs. The only change is centering the input
(subtracting the training mean) before encoding, inside the model.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import nn
import coremltools as ct

BATCH_SIZES = [2 ** k for k in range(1, 12)]  # 2, 4, ..., 2048

DEFAULTS = {
    #            shape        classes  epochs  n_test  blocks
    "digits":   ((1, 8, 8),    10,      30,     None,   2),
    "mnist":    ((1, 28, 28),  10,      5,      1000,   3),
    "cifar10":  ((3, 32, 32),  10,      30,     1000,   3),
    "cifar100": ((3, 32, 32),  100,     40,     1000,   3),
}


# --------------------------------------------------
# Data
# --------------------------------------------------
def load_dataset(name, root):
    """Returns X_train, y_train, X_test, y_test as float32 (N, C, H, W) in 0-1 and int64 labels."""
    if name == "digits":
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        d = load_digits()
        X = (d.images / 16.0).astype(np.float32)[:, None, :, :]
        X_tr, X_te, y_tr, y_te = train_test_split(X, d.target, test_size=0.2, random_state=42)
        return X_tr, y_tr.astype(np.int64), X_te, y_te.astype(np.int64)

    import torchvision
    if name == "mnist":
        tr = torchvision.datasets.MNIST(root, train=True, download=True)
        te = torchvision.datasets.MNIST(root, train=False, download=True)
        X_tr = tr.data.numpy().astype(np.float32)[:, None] / 255.0
        X_te = te.data.numpy().astype(np.float32)[:, None] / 255.0
        return X_tr, tr.targets.numpy().astype(np.int64), X_te, te.targets.numpy().astype(np.int64)

    cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    X_tr = tr.data.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    X_te = te.data.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return X_tr, np.array(tr.targets, dtype=np.int64), X_te, np.array(te.targets, dtype=np.int64)


# --------------------------------------------------
# CNN (VGG-style: blocks of two 3x3 convs + max pool)
# --------------------------------------------------
class CNNModel(nn.Module):
    def __init__(self, shape, n_classes, n_blocks, mean, std):
        super().__init__()
        self.shape = shape
        c, h, w = shape
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, c, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, c, 1, 1))

        layers, in_ch = [], c
        for out_ch in [32, 64, 128][:n_blocks]:
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
                nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
            h, w = h // 2, w // 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * h * w, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, X):
        x = X.reshape(-1, *self.shape)
        x = (x - self.mean) / self.std
        return self.classifier(self.features(x))


def augment(x):
    """Random crop (pad 4) + horizontal flip, for CIFAR training only."""
    n, _, h, w = x.shape
    x = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    i = np.random.randint(0, 9)
    j = np.random.randint(0, 9)
    x = x[:, :, i:i + h, j:j + w]
    flip = torch.rand(n, device=x.device) < 0.5
    x[flip] = x[flip].flip(3)
    return x


def train_cnn(model, X_tr, y_tr, epochs, use_aug, device):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    X = torch.tensor(X_tr)
    y = torch.tensor(y_tr)
    n = len(X)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            xb, yb = X[idx].to(device), y[idx].to(device)
            if use_aug:
                xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb.reshape(len(xb), -1)), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        print(f"  CNN epoch {epoch + 1}/{epochs}  loss {total / n:.4f}", flush=True)
    return model.cpu().eval()


# --------------------------------------------------
# HDC (Sri's method)
# --------------------------------------------------
class HDCModel(nn.Module):
    def __init__(self, input_size, D, n_classes, mean, seed=42):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        enc = torch.randint(0, 2, (D, input_size), generator=g).float() * 2 - 1
        self.register_buffer("encoding_matrix", enc)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1))
        self.register_buffer("class_hvs", torch.zeros(D, n_classes))

    def encode(self, X):
        return ((X - self.mean) @ self.encoding_matrix.T >= 0).float() * 2 - 1

    def train_hd(self, X, y, n_classes):
        sums = torch.zeros(self.encoding_matrix.shape[0], n_classes)
        for i in range(0, len(X), 1000):
            hv = self.encode(X[i:i + 1000])
            sums.index_add_(1, y[i:i + 1000], hv.T)
        self.class_hvs = (sums >= 0).float() * 2 - 1

    def forward(self, X):
        return self.encode(X) @ self.class_hvs


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def accuracy(model, X, y):
    with torch.no_grad():
        preds = []
        for i in range(0, len(X), 1000):
            preds.append(model(torch.tensor(X[i:i + 1000])).argmax(1))
        return (torch.cat(preds).numpy() == y).mean() * 100


def convert_all(model, name, input_size, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    for b in BATCH_SIZES:
        example = torch.rand(b, input_size)
        with torch.no_grad():
            traced = torch.jit.trace(model, example)
        ml = ct.convert(
            traced,
            inputs=[ct.TensorType(name="X", shape=(b, input_size))],
            minimum_deployment_target=ct.target.iOS16,
        )
        path = os.path.join(out_dir, f"{name}_Batch{b}_Inference.mlpackage")
        ml.save(path)
        print(f"  saved {path}", flush=True)


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DEFAULTS))
    p.add_argument("--out", default="Datasets")
    p.add_argument("--data-root", default="data")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--n-test", type=int, default=None,
                   help="test samples exported for the app (default: all for digits, 1000 otherwise)")
    p.add_argument("--hdc-dim", type=int, default=2000)
    args = p.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    shape, n_classes, epochs, n_test, n_blocks = DEFAULTS[args.dataset]
    epochs = args.epochs or epochs
    X_tr, y_tr, X_te, y_te = load_dataset(args.dataset, args.data_root)
    n_test = min(args.n_test or n_test or len(X_te), len(X_te))
    F = int(np.prod(shape))
    print(f"{args.dataset}: train {len(X_tr)}, test {len(X_te)} (exporting {n_test}), "
          f"features {F}, classes {n_classes}, device {device}")

    out = os.path.join(args.out, args.dataset)
    os.makedirs(out, exist_ok=True)

    # CNN
    print("Training CNN...")
    ch_mean = X_tr.mean(axis=(0, 2, 3))
    ch_std = X_tr.std(axis=(0, 2, 3)) + 1e-6
    cnn = CNNModel(shape, n_classes, n_blocks, ch_mean, ch_std)
    cnn = train_cnn(cnn, X_tr, y_tr, epochs, args.dataset.startswith("cifar"), device)
    X_tr_flat = X_tr.reshape(len(X_tr), -1)
    X_te_flat = X_te.reshape(len(X_te), -1)
    cnn_acc = accuracy(cnn, X_te_flat, y_te)
    cnn_acc_sub = accuracy(cnn, X_te_flat[:n_test], y_te[:n_test])
    print(f"CNN test accuracy: {cnn_acc:.2f}% (exported subset: {cnn_acc_sub:.2f}%)")

    # HDC
    print(f"Training HDC (D = {args.hdc_dim})...")
    hdc = HDCModel(F, args.hdc_dim, n_classes, X_tr_flat.mean(axis=0))
    hdc.train_hd(torch.tensor(X_tr_flat), torch.tensor(y_tr), n_classes)
    hdc_acc = accuracy(hdc, X_te_flat, y_te)
    hdc_acc_sub = accuracy(hdc, X_te_flat[:n_test], y_te[:n_test])
    print(f"HDC test accuracy: {hdc_acc:.2f}% (exported subset: {hdc_acc_sub:.2f}%)")

    # Core ML
    print("Converting CNN...")
    convert_all(cnn, "CNN", F, os.path.join(out, "CNN"))
    print("Converting HDC...")
    convert_all(hdc, "HDC", F, os.path.join(out, "HDC"))

    # Test data for the app
    X_te_flat[:n_test].astype("<f4").tofile(os.path.join(out, "test_X.f32"))
    y_te[:n_test].astype("<i4").tofile(os.path.join(out, "test_y.i32"))
    meta = {
        "dataset": args.dataset,
        "n": int(n_test),
        "features": F,
        "classes": n_classes,
        "shape": list(shape),
        "batch_sizes": BATCH_SIZES,
        "cnn_epochs": epochs,
        "cnn_params": sum(p.numel() for p in cnn.parameters()),
        "cnn_acc_full": round(float(cnn_acc), 2),
        "cnn_acc_subset": round(float(cnn_acc_sub), 2),
        "hdc_dim": args.hdc_dim,
        "hdc_acc_full": round(float(hdc_acc), 2),
        "hdc_acc_subset": round(float(hdc_acc_sub), 2),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"Done. Copy the folder {out} to the device.")


if __name__ == "__main__":
    main()
