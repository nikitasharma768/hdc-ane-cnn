# hdc_accuracy_check.py  - run in Google Colab (Runtime > Change runtime type > T4 GPU)
# Checks WHY HDC accuracy is low, on MNIST and CIFAR-10, using the same encoding as build_models.py.
# Compares:
#   A) current method   : one pass, binary (+1/-1) class vectors          (what the poster numbers used)
#   B) + retraining     : 20 extra passes that fix mistakes (perceptron-style)
#   C) non-linear enc.  : cos/sin random projection + retraining (like Table 1 "non-linear")
# Usage in Colab:  !python hdc_accuracy_check.py
import torch, torchvision, numpy as np

dev = "cuda" if torch.cuda.is_available() else "cpu"
D, EPOCHS = 2000, 20
torch.manual_seed(42)

def load(name):
    T = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.CIFAR10
    tr, te = T("data", train=True, download=True), T("data", train=False, download=True)
    Xtr = torch.tensor(np.array(tr.data), dtype=torch.float32).reshape(len(tr.data), -1) / 255
    Xte = torch.tensor(np.array(te.data), dtype=torch.float32).reshape(len(te.data), -1) / 255
    return Xtr.to(dev), torch.tensor(tr.targets).to(dev), Xte.to(dev), torch.tensor(te.targets).to(dev)

def acc(C, H, y):
    Cn = C / C.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return ((H @ Cn.T).argmax(1) == y).float().mean().item() * 100

def one_pass(H, y, K):
    C = torch.zeros(K, H.shape[1], device=dev)
    C.index_add_(0, y, H)
    return C

def retrain(H, y, C, epochs=EPOCHS, lr=1.0, bs=1000):
    C = C.clone()
    for _ in range(epochs):
        for i in range(0, len(H), bs):
            h, t = H[i:i+bs], y[i:i+bs]
            p = (h @ (C / C.norm(dim=1, keepdim=True)).T).argmax(1)
            w = p != t
            C.index_add_(0, t[w], lr * h[w])
            C.index_add_(0, p[w], -lr * h[w])
    return C

for name in ["mnist", "cifar10"]:
    Xtr, ytr, Xte, yte = load(name)
    F, K = Xtr.shape[1], 10
    mean = Xtr.mean(0)

    # A + B: same encoding as build_models.py (random +/-1 matrix, sign)
    P = (torch.randint(0, 2, (F, D), device=dev).float() * 2 - 1)
    enc = lambda X: torch.where((X - mean) @ P >= 0, 1.0, -1.0)
    Htr, Hte = enc(Xtr), enc(Xte)
    C = one_pass(Htr, ytr, K)
    a_cur = ((Hte @ torch.where(C >= 0, 1.0, -1.0).T).argmax(1) == yte).float().mean().item() * 100
    a_rt = acc(retrain(Htr, ytr, C), Hte, yte)

    # C: non-linear encoding + retraining
    G = torch.randn(F, D, device=dev) * (1.0 / np.sqrt(F)) * 4
    b = torch.rand(D, device=dev) * 2 * np.pi
    nl = lambda X: torch.cos((X - mean) @ G + b) * torch.sin((X - mean) @ G)
    Ntr, Nte = nl(Xtr), nl(Xte)
    a_nl = acc(retrain(Ntr, ytr, one_pass(Ntr, ytr, K)), Nte, yte)

    print(f"{name:8s} D={D} | current {a_cur:5.1f}% | +retrain {a_rt:5.1f}% | non-linear+retrain {a_nl:5.1f}%")
