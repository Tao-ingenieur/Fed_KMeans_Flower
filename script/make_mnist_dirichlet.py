#!/usr/bin/env python3
"""
make_mnist_dirichlet.py
Create Non-IID MNIST partitions via Dirichlet label skew and
MATERIALIZE each client's dataset as .npz (X, y), not just indices.

Output layout:
  data/MNIST/dirichlet/alpha{alpha}_clients{N}_seed{S}/
      meta.json
      client_000.npz  # X: [Ni, 784] float32 (or [Ni,1,28,28] if --no_flatten), y: [Ni] int64
      client_001.npz
      ...

Usage:
  python script/make_mnist_dirichlet.py \
    --data_root data \
    --out_root  data/MNIST/dirichlet \
    --alpha 0.5 --num_clients 30 --seed 1

Notes:
- This duplicates pixels on disk (vs. index-only). Ensure you have enough disk space.
- Default saves flattened X [N,784] float32. Use --no_flatten to keep [N,1,28,28].
- Uses np.savez or np.savez_compressed based on --compress flag.
"""

import argparse, json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from torchvision import datasets, transforms


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)


def load_mnist_all(data_root: Path, flatten: bool, dtype: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the full MNIST training set and return (X, y).
    
    Args:
        data_root: Path to MNIST data directory
        flatten: If True, reshape X to [N, 784]; else [N, 1, 28, 28]
        dtype: Data type for X ('float32' or 'float16')
    
    Returns:
        X: Image data, shape depends on `flatten`
        y: Labels, shape [N]
    """
    
    
    tfm = transforms.Compose([transforms.ToTensor()])
    ds = datasets.MNIST(root=str(data_root), train=True, download=False, transform=tfm)
    n = len(ds)
    if flatten:
        X = np.empty((n, 28 * 28), dtype=np.float32 if dtype == "float32" else np.float16)
    else:
        X = np.empty((n, 1, 28, 28), dtype=np.float32 if dtype == "float32" else np.float16)
    y = np.empty((n,), dtype=np.int64)

    for i in range(n):
        xi, lbl = ds[i]      # xi: torch.Tensor (1,28,28) in [0,1]
        arr = xi.numpy()
        if flatten:
            X[i] = arr.reshape(-1)
        else:
            X[i] = arr
        y[i] = int(lbl)
    return X, y


def dirichlet_partition(y: np.ndarray, num_clients: int, alpha: float) -> List[np.ndarray]:
    """
    Partition dataset indices using Dirichlet distribution for label skew.
    
    Each class is split across clients according to Dirichlet-drawn proportions.
    Ensures no overlap: each sample assigned to exactly one client.
    
    Args:
        y: Array of labels of length N
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (smaller → more non-IID)
    
    Returns:
        List of arrays: each contains the indices assigned to that client
    """
    
    labels = np.unique(y)
    idx_by_class = {c: np.where(y == c)[0] for c in labels}

    # shuffle indices within each class
    for c in labels:
        np.random.shuffle(idx_by_class[c])

    # proportions: shape (num_classes, num_clients)
    proportions = np.random.dirichlet(alpha=[alpha] * num_clients, size=len(labels))

    client_indices = [[] for _ in range(num_clients)]
    for ci, c in enumerate(labels):
        cls_idx = idx_by_class[c]
        n = len(cls_idx)
        counts = (proportions[ci] * n).astype(int)
        # adjust rounding
        while counts.sum() < n:
            counts[np.argmax(proportions[ci])] += 1
        while counts.sum() > n:
            counts[np.argmin(proportions[ci])] -= 1
        # slice class indices for each client
        start = 0
        for k in range(num_clients):
            end = start + counts[k]
            take = cls_idx[start:end]
            client_indices[k].append(take)
            start = end

    client_indices = [
        np.concatenate(parts) if len(parts) > 0 else np.array([], dtype=np.int64)
        for parts in client_indices
    ]
    # final shuffle per-client
    for k in range(num_clients):
        np.random.shuffle(client_indices[k])
    return client_indices


def hist10(y: np.ndarray, idx: np.ndarray) -> list[int]:
    if len(idx) == 0:
        return [0]*10
    vals, cnts = np.unique(y[idx], return_counts=True)
    h = [0]*10
    for v, c in zip(vals, cnts):
        h[int(v)] = int(c)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/MNIST", type=str, help="Path containing MNIST/raw")
    ap.add_argument("--out_root",  default="data/MNIST/dirichlet", type=str)
    ap.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha (smaller=more skewed)")
    ap.add_argument("--num_clients", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no_flatten", action="store_true", help="Save as [N,1,28,28] instead of [N,784]")
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--compress", action="store_true", help="Use np.savez_compressed (smaller, slower)")
    args = ap.parse_args()

    # Input validation
    assert args.alpha > 0, "Alpha must be positive"
    assert args.num_clients > 0, "Number of clients must be positive"

    seed_everything(args.seed)

    data_root = Path(args.data_root)
    out_root  = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    flatten = not args.no_flatten

    # 1) load whole MNIST train
    X_all, y_all = load_mnist_all(data_root, flatten=flatten, dtype=args.dtype)
    n_total = len(y_all)
    print(f"[INFO] Loaded MNIST train: X={X_all.shape}, y={y_all.shape}")

    # 2) partition by Dirichlet
    parts = dirichlet_partition(y_all, num_clients=args.num_clients, alpha=args.alpha)
    run_dir = out_root / f"alpha{args.alpha}_clients{args.num_clients}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 3) save meta
    meta = {
        "scheme": "dirichlet",
        "alpha": args.alpha,
        "num_clients": args.num_clients,
        "seed": args.seed,
        "flatten": bool(flatten),
        "dtype": args.dtype,
        "n_total": int(n_total),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[INFO] Write to: {run_dir}")

    # 4) materialize each client's (X, y) as .npz
    saved = 0
    for k, idx in enumerate(parts):
        idx = np.asarray(idx, dtype=np.int64)
        Xk = X_all[idx]
        yk = y_all[idx]
        out_file = run_dir / f"client_{k:03d}.npz"
        if args.compress:
            np.savez_compressed(out_file, X=Xk, y=yk)
        else:
            np.savez(out_file, X=Xk, y=yk)
        saved += len(idx)
        # quick label histogram for sanity (not saved separately)
        print(f"[OK] client_{k:03d}: n={len(idx)}, label_hist={hist10(y_all, idx)} -> {out_file.name}")

    print(f"[DONE] clients={args.num_clients}, total_assigned={saved} (expected {n_total})")


if __name__ == "__main__":
    main()
