# sourceCode Directory

This folder contains Python scripts for federated experiments, plotting results, and comparing runs.

---

## 1. K-Means Implementation
- **client_kmeans.py** — Federated K-Means client.
- **server_kmeans.py** — Federated K-Means server (Flower strategy) with **full**, **random**, or **adaptive** client selection.


## 2. Plotting and Comparison Tools
- **plot_kmeans.py** — Plots CSV outputs from `server_kmeans.py`.
  ```bash
  python plot_kmeans.py --run_dir /home/ubuntu/output/kmeans-xxx
  ```

- **compare_kmeans_runs.py** — Compares two federated K-Means runs (e.g., Full vs Random).
  ```bash
  python sourceCode/compare_kmeans_runs.py \
    ~/output/kmeans-20250901-2xxx \
    ~/output/kmeans-20250901-2yyy \
    --labels full Random
  ```

- **evaluate_kmeans_NMI.py** — Evaluate a saved K-Means model on MNIST test set and compute NMI
  ```bash
  python sourceCode/evaluate_kmeans_NMI.py \
    --model   ~/output/kmeans-xxx/final_model.npz \
    --raw_dir ~/data/MNIST/raw \
    --report_acc
  ```

