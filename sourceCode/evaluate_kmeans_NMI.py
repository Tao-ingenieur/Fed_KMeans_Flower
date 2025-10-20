#!/usr/bin/env python3
"""
Evaluate a saved K-Means model on MNIST test set and report NMI (+ optional ACC).

Expected model file:
  final_model.npz with key 'centroids' (shape: [K, D])

Expected MNIST raw files (either .gz or uncompressed):
  t10k-images-idx3-ubyte[.gz]
  t10k-labels-idx1-ubyte[.gz]

Usage:
  python evaluate_kmeans_NMI.py \
    --model /path/to/final_model.npz \
    --raw_dir /path/to/MNIST/raw \
    [--report_acc] \
    [--out_csv /path/to/preds.csv] \
    [--limit 0]

Notes:
  - --report_acc needs scipy (pip install scipy).
"""

import argparse
import gzip
from pathlib import Path
import struct
import numpy as np

# --- Metrics ---
try:
    from sklearn.metrics import normalized_mutual_info_score as nmi_score
except Exception as e:
    raise SystemExit(
        "scikit-learn is required for NMI.\n"
        "Install: pip install scikit-learn"
    )

def try_acc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, str]:
    """
    Compute clustering ACC via Hungarian matching.
    Returns: (acc, msg). If scipy not installed, returns (nan, hint).
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return float("nan"), "Install scipy to enable ACC: pip install scipy"

    # Build contingency matrix C [n_clusters_pred x n_classes_true]
    k_pred = int(np.max(y_pred)) + 1
    k_true = int(np.max(y_true)) + 1
    C = np.zeros((k_pred, k_true), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        C[p, t] += 1

    # Hungarian on cost = max(C) - C  (maximize matches)
    cost = C.max() - C
    r_ind, c_ind = linear_sum_assignment(cost)
    matched = C[r_ind, c_ind].sum()
    acc = matched / len(y_true) if len(y_true) > 0 else float("nan")
    return float(acc), ""

# ---------------- I/O helpers for MNIST IDX format ----------------

def _open_maybe_gz(path: Path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")

def load_idx_images(path: Path) -> np.ndarray:
    """
    Load IDX3 images (MNIST). Returns float32 array of shape [N, 28*28] in [0,1].
    Accepts .gz or uncompressed file.
    """
    with _open_maybe_gz(path) as f:
        magic, = struct.unpack(">I", f.read(4))
        if magic != 0x00000803:
            raise ValueError(f"Not an IDX3-ubyte image file: magic={hex(magic)} at {path}")
        n, rows, cols = struct.unpack(">III", f.read(12))
        buf = f.read(rows * cols * n)
    X = np.frombuffer(buf, dtype=np.uint8).reshape(n, rows * cols).astype(np.float32)
    X /= 255.0  # scale to [0,1]
    return X

def load_idx_labels(path: Path) -> np.ndarray:
    """
    Load IDX1 labels (MNIST). Returns int64 array of shape [N].
    """
    with _open_maybe_gz(path) as f:
        magic, = struct.unpack(">I", f.read(4))
        if magic != 0x00000801:
            raise ValueError(f"Not an IDX1-ubyte label file: magic={hex(magic)} at {path}")
        n, = struct.unpack(">I", f.read(4))
        buf = f.read(n)
    y = np.frombuffer(buf, dtype=np.uint8).astype(np.int64)
    return y

def find_mnist_paths(raw_dir: Path):
    """
    Try gz first, then uncompressed.
    """
    img_gz = raw_dir / "t10k-images-idx3-ubyte.gz"
    lbl_gz = raw_dir / "t10k-labels-idx1-ubyte.gz"
    img = raw_dir / "t10k-images-idx3-ubyte"
    lbl = raw_dir / "t10k-labels-idx1-ubyte"

    if img_gz.exists() and lbl_gz.exists():
        return img_gz, lbl_gz
    if img.exists() and lbl.exists():
        return img, lbl
    raise FileNotFoundError(
        f"Could not find MNIST test files in {raw_dir}.\n"
        f"Looked for: {img_gz.name}/{lbl_gz.name} or {img.name}/{lbl.name}"
    )

# ---------------- K-Means prediction ----------------

def assign_to_centroids(X: np.ndarray, C: np.ndarray, batch: int = 8192) -> np.ndarray:
    """
    Assign each row in X to nearest centroid in C (squared Euclidean).
    Memory-safe via batching.
    X: [N, D], C: [K, D] -> returns labels [N]
    """
    N, D = X.shape
    K, Dc = C.shape
    if D != Dc:
        raise ValueError(f"Dim mismatch: X has D={D}, centroids have D={Dc}")
    y_pred = np.empty(N, dtype=np.int64)
    c2 = np.sum(C * C, axis=1)  # [K]
    for i in range(0, N, batch):
        j = min(i + batch, N)
        Xi = X[i:j]                       # [B, D]
        x2 = np.sum(Xi * Xi, axis=1, keepdims=True)  # [B,1]
        dist2 = x2 + c2[None, :] - 2.0 * Xi.dot(C.T) # [B,K]
        y_pred[i:j] = np.argmin(dist2, axis=1)
    return y_pred

# ---------------- Main ----------------

def main():
    ap = argparse.ArgumentParser(description="Evaluate saved K-Means (centroids) on MNIST test set: NMI (+ optional ACC).")
    ap.add_argument("--model", required=True, help="Path to final_model.npz (with key 'centroids')")
    ap.add_argument("--raw_dir", required=True, help="Path to MNIST raw directory (contains t10k-*.ubyte[.gz])")
    ap.add_argument("--out_csv", default="", help="Optional path to save predictions CSV (true_label,pred_cluster)")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit of test samples (0 = use all)")
    ap.add_argument("--report_acc", action="store_true", help="Also compute clustering accuracy via Hungarian (needs scipy)")
    args = ap.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    raw_dir = Path(args.raw_dir).expanduser().resolve()

    if not model_path.exists():
        raise SystemExit(f"[ERR] model file not found: {model_path}")
    if not raw_dir.exists():
        raise SystemExit(f"[ERR] raw_dir not found: {raw_dir}")

    # Load centroids
    data = np.load(model_path)
    if "centroids" in data:
        C = data["centroids"]
    elif "centers" in data:  # fallback if you happened to save with this key
        C = data["centers"]
    else:
        raise SystemExit("[ERR] final_model.npz missing key 'centroids' (or 'centers').")

    # Load MNIST test
    img_path, lbl_path = find_mnist_paths(raw_dir)
    X = load_idx_images(img_path)
    y = load_idx_labels(lbl_path)

    if len(X) != len(y):
        raise SystemExit(f"[ERR] length mismatch images({len(X)}) vs labels({len(y)})")

    if args.limit and args.limit > 0:
        X = X[:args.limit]
        y = y[:args.limit]
        print(f"[INFO] Using first {len(X)} test samples due to --limit")

    # Predict cluster ids
    y_pred = assign_to_centroids(X, C)

    # Metrics
    nmi = nmi_score(y, y_pred, average_method="arithmetic")

    print("\n===== MNIST K-Means Evaluation =====")
    print(f"model   : {model_path}")
    print(f"raw_dir : {raw_dir}")
    print(f"samples : {len(X)}")
    print(f"K       : {C.shape[0]}")
    print(f"D       : {C.shape[1]}")
    print(f"NMI     : {nmi:.6f}")

    if args.report_acc:
        acc, msg = try_acc(y, y_pred)
        if np.isfinite(acc):
            print(f"ACC     : {acc:.4f}  (Hungarian matched)")
        else:
            print(f"ACC     : N/A ({msg})")

    print()

    # Optional: save predictions
    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w") as f:
            f.write("true_label,pred_cluster\n")
            for t, p in zip(y, y_pred):
                f.write(f"{int(t)},{int(p)}\n")
        print(f"[OK] Saved predictions to {out_p}")

if __name__ == "__main__":
    main()
