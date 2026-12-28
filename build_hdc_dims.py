"""
build_hdc_dims.py

HDC dimensionality sweep (Sri's request): one batch size (256), hypervector
dimensions D = 500, 1000, 2000, 4000, 8000, 10000.

For each D this makes a small dataset folder the benchmark app can open as-is:
    DimSweep/<dataset>/<dataset>_D<D>/
        meta.json        ("dataset" is "<dataset>_D<D>", so the CSV records D)
        test_X.f32, test_y.i32   (same test images as the main runs)
        HDC/HDC_Batch256_Inference.mlpackage

Usage:
    python build_hdc_dims.py --dataset digits
    python build_hdc_dims.py --dataset cifar10 --dims 500 1000 2000 4000 8000 10000 --batch 256
"""
import argparse
import json
import os

import numpy as np
import torch
import coremltools as ct

from build_models import DEFAULTS, load_dataset, HDCModel, accuracy

DIMS = [500, 1000, 2000, 4000, 8000, 10000]


def convert(model, input_size, batch, path):
    model.eval()
    example = torch.rand(batch, input_size)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    ml = ct.convert(traced, inputs=[ct.TensorType(name="X", shape=(batch, input_size))],
                    minimum_deployment_target=ct.target.iOS16)
    ml.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DEFAULTS))
    p.add_argument("--dims", type=int, nargs="+", default=DIMS)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--out", default="DimSweep")
    p.add_argument("--data-root", default="data")
    p.add_argument("--n-test", type=int, default=None)
    args = p.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    shape, n_classes, _, n_test, _ = DEFAULTS[args.dataset]
    X_tr, y_tr, X_te, y_te = load_dataset(args.dataset, args.data_root)
    n_test = min(args.n_test or n_test or len(X_te), len(X_te))
    F = int(np.prod(shape))
    X_tr = X_tr.reshape(len(X_tr), -1)
    X_te = X_te.reshape(len(X_te), -1)
    mean = X_tr.mean(axis=0)
    summary = []

    for D in args.dims:
        name = f"{args.dataset}_D{D}"
        out = os.path.join(args.out, args.dataset, name)
        os.makedirs(os.path.join(out, "HDC"), exist_ok=True)
        hdc = HDCModel(F, D, n_classes, mean)
        hdc.train_hd(torch.tensor(X_tr), torch.tensor(y_tr), n_classes)
        acc_full = accuracy(hdc, X_te, y_te)
        acc_sub = accuracy(hdc, X_te[:n_test], y_te[:n_test])
        convert(hdc, F, args.batch, os.path.join(out, "HDC", f"HDC_Batch{args.batch}_Inference.mlpackage"))
        X_te[:n_test].astype("<f4").tofile(os.path.join(out, "test_X.f32"))
        y_te[:n_test].astype("<i4").tofile(os.path.join(out, "test_y.i32"))
        meta = {"dataset": name, "base_dataset": args.dataset, "n": int(n_test), "features": F,
                "classes": n_classes, "shape": list(shape), "batch_sizes": [args.batch],
                "hdc_dim": D, "hdc_acc_full": round(float(acc_full), 2),
                "hdc_acc_subset": round(float(acc_sub), 2)}
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        summary.append((D, acc_sub))
        print(f"{name}: HDC accuracy {acc_sub:.2f}% (test subset), saved {out}", flush=True)

    print("\nD      accuracy")
    for D, a in summary:
        print(f"{D:<6} {a:.2f}%")


if __name__ == "__main__":
    main()
