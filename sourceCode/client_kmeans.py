#!/usr/bin/env python3
# Federated K-means client (partition-only version).
# - Requires a pre-materialized Dirichlet partition NPZ passed via --partition_npz.
# - Reads server address and simulation parameters from config.yaml.
# - Reads per-client attributes (region/type/plugged) from clients.json.
# - Simulates train/comm time and energy using config (no real CPU timing).

import argparse
import json
import re
import socket
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any
from sklearn.metrics import normalized_mutual_info_score

import flwr as fl
import numpy as np
import yaml
 
# --------------------------- Flower helpers ---------------------------

# Convert Flower Parameters object to a list of NumPy arrays
def parameters_to_ndarrays(parameters: fl.common.Parameters) -> List[np.ndarray]:
    return fl.common.parameters_to_ndarrays(parameters)  # type: ignore

## Convert a list of NumPy arrays to a Flower Parameters object
def ndarrays_to_parameters(ndarrays: List[np.ndarray]) -> fl.common.Parameters:
    return fl.common.ndarrays_to_parameters(ndarrays)  # type: ignore

# --------------------------- I/O utils --------------------------------

def load_yaml(path: str) -> Dict[str, Any]:
    # Convert path to absolute, resolving ~, and check if file exists
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"config.yaml not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        # Read and parse YAML file into a dictionary
        return yaml.safe_load(f)

def load_clients_json(path: str) -> Dict[str, Any]:
    # Convert path to absolute, resolving ~
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"clients.json not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        # Read and parse JSON file into a dictionary
        return json.load(f)

def cid_to_index(cid: str) -> int:
    """
    Map CID like 'client-001' -> 1, 'client-021' -> 21.
    If no trailing number, fallback to 0.
    """
    # Extract trailing digits from CID using regex
    m = re.search(r"(\d+)$", cid)
    if not m:
        return 0 # return 0 will trigger warning
    # Convert extracted digits to integer
    n = int(m.group(1))
    # Ensure index is at least 0
    return max(0, n)  


def resolve_client_entry(clients: Dict[str, Any], cid: str) -> Dict[str, Any]:
    arr = clients.get("clients", [])
    if not arr:
        raise ValueError("clients.json has no 'clients' array.")

    # Map CID to index
    idx = cid_to_index(cid)
    if idx < 1 or idx > len(arr):
        # fallback to first entry
        print(f"[WARN] CID '{cid}' maps to index {idx}, out of range; using clients[1].", file=sys.stderr)
        idx = 1

    # Return client entry at index (adjust for 0-based indexing of python)
    return arr[idx - 1]


# --------------------------- Data loading -----------------------------

def load_partition_npz(npz_path: str) -> np.ndarray:
    p = Path(npz_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Partition NPZ not found: {p}")
    with np.load(str(p)) as f:
        # Check if 'X' key exists in NPZ file
        if "X" not in f:
            raise KeyError(f"{p} must contain key 'X' (got keys: {list(f.keys())})")
        # Load data from 'X' key
        X = f["X"]
    # Reshape array to 2D if it has 3 or more dimensions (e.g., [N,1,28,28] -> [N,784])    
    if X.ndim >= 3:  # e.g., [N,1,28,28]
        X = X.reshape(X.shape[0], -1)
    # Convert to float32, avoiding unnecessary copy    
    X = X.astype(np.float32, copy=False)
    return X

# --------------------------- Simulation models ------------------------

# def sample_comm_time_seconds(region_cfg: Dict[str, Any]) -> float:
#     # Get mean round-trip time (RTT) in milliseconds, default to 50.0
#     mean = float(region_cfg.get("rtt_mean_ms", 50.0))
#     # Get RTT jitter in milliseconds, default to 10.0
#     jitter = float(region_cfg.get("rtt_jitter_ms", 10.0))
#     # Sample RTT from uniform distribution between (mean - jitter) and (mean + jitter)
#     rtt_ms = np.random.uniform(low=max(0.0, mean - jitter), high=mean + jitter)
#     # Convert RTT from milliseconds to seconds, ensuring non-negative
#     return max(0.0, rtt_ms) / 1000.0

def sample_comm_time_seconds(region_cfg: Dict[str, Any]) -> float:
    """
    Sample end-to-end communication time for one FL round.
    Model: T_comm = RTT + (packet_size_kb / uplink_kBps)
    - RTT uses Uniform(mean - jitter, mean + jitter) in seconds
    - Transmission time uses given packet size and uplink throughput (no jitter here for simplicity)
    """
    mean_ms   = float(region_cfg.get("rtt_mean_ms", 50.0))
    jitter_ms = float(region_cfg.get("rtt_jitter_ms", 10.0))
    #pkt_kb    = float(region_cfg.get("packet_size_kb", 0.0))
    #uplink    = float(region_cfg.get("uplink_kBps", 0.0))

    # RTT with jitter
    rtt_ms = np.random.uniform(low=max(0.0, mean_ms - jitter_ms), high=mean_ms + jitter_ms)
    rtt_s  = max(0.0, rtt_ms) / 1000.0

    # Transmission time (guard against zero/negative uplink)
    #tx_s = (pkt_kb / uplink) if uplink > 0.0 else 0.0
    tx_s = 0.0

    return rtt_s + tx_s


def simulate_train_time_seconds(
    device_cfg: Dict[str, Any],
    n_samples: int,
    L: int #local iteration times
) -> float:
    # Get mean training time per 1000 samples in milliseconds, default to 200.0
    mean_ms = float(device_cfg.get("time_per_1k_samples_ms_mean", 200.0))
    # Get jitter for training time per 1000 samples in milliseconds, default to 20.0
    jitter_ms = float(device_cfg.get("time_per_1k_samples_ms_jitter", 20.0))
    # Sample training time per 1000 samples from uniform distribution, ensuring at least 1.0 ms
    per1k_ms = np.random.uniform(low=max(1.0, mean_ms - jitter_ms), high=mean_ms + jitter_ms)
    # Calculate total training time in milliseconds: L * (n_samples / 1000) * time_per_1k
    t_ms = L * (n_samples / 1000.0) * per1k_ms
    # Convert to seconds and ensure non-negative
    return max(0.0, t_ms / 1000.0)

# Calculate total energy consumption in Joules
# Combines computation energy (k_comp_J_per_s * t_train_s) 
# and communication energy (k_comm_J_per_s * t_comm_s)
def energy_from_times(
    k_comp_J_per_s: float,
    k_comm_J_per_s: float,
    t_train_s: float,
    t_comm_s: float
) -> float:
    return k_comp_J_per_s * t_train_s + k_comm_J_per_s * t_comm_s

# --------------------------- Local E-step -----------------------------
# Compute squared Euclidean distances between data points X [N,D] and centroids C [K,D]
def assign_labels(X: np.ndarray, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    #sum of squared elements for each data point
    x2 = (X * X).sum(axis=1, keepdims=True)        # [N,1]
    #sum of squared elements for each centroid
    c2 = (C * C).sum(axis=1, keepdims=True).T      # [1,K]
    #squared Euclidean distances via broadcasting
    dist2 = x2 + c2 - 2.0 * (X @ C.T)              # [N,K]
    # Ensure non-negative distances
    dist2 = np.maximum(dist2, 0.0) 
    ## Assign each data point to the nearest centroid                
    labels = dist2.argmin(axis=1)                  # [N]
    return labels, dist2

def assign_and_summarize(X: np.ndarray, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    '''
    The assign_and_summarize function is a step in K-means clustering. 
    It computes squared Euclidean distances between data points X ([N, D]) and centroids C ([K, D]).
    It also assigns each point to the nearest centroid.
    
    Return Values:
    sum_mat (np.float32, [K, D]): Sum of points for each cluster.
    count_vec (np.int64, [K]): Number of points in each cluster.
    sse (float): Total squared distance from points to their assigned centroids.
    nmi (float): Normalized Mutual Information between global assignment and local assignment.    
    '''
        
    labels, dist2 = assign_labels(X, C)
    K, D = C.shape
    
    # Initialize arrays for sums and counts per cluster
    sum_mat = np.zeros((K, D), dtype=np.float64)
    count_vec = np.zeros((K,), dtype=np.int64)
    
    # Aggregate sums and counts for each cluster
    for k in range(K):
        idx = (labels == k)
        if np.any(idx):
            sum_mat[k] = X[idx].sum(axis=0)
            count_vec[k] = int(idx.sum())

    # Compute sum of squared errors (SSE)
    sse = float(dist2[np.arange(X.shape[0]), labels].sum())
    
    #calculate NMI
    local_C = C.copy()
    for k in range(K):
        if count_vec[k] > 0:
            local_C[k] = sum_mat[k] / count_vec[k]
    
    labels_global = labels
    labels_local, _ = assign_labels(X, local_C)
    nmi = float(normalized_mutual_info_score(labels_local, labels_global))

    # Return sums, counts, and SSE with specified dtypes
    return sum_mat.astype(np.float32), count_vec.astype(np.int64), sse, nmi

# ------------------------------ Client -------------------------------

class KMeansClient(fl.client.Client):
    """Flower client for Federated K-means using pre-saved partitions and simulated timing/energy."""

    def __init__(self, cid: str, partition_npz: str, cfg: Dict[str, Any], client_entry: Dict[str, Any]):
        # Initialize client with unique ID, data partition, config, and client metadata
        self.cid = cid
        self.cfg = cfg
        self.client_entry = client_entry

        # Load data from NPZ file
        print(f"[{cid}] Loading partition NPZ: {partition_npz}")
        self.X = load_partition_npz(partition_npz)
        print(f"[{cid}] Loaded X: {self.X.shape}")

        # Resolve sim parameters needed at client side
        self.region_key = str(client_entry.get("region", "R1")) # Default region: R1
        self.type_key = str(client_entry.get("type", "T2"))
        
        # Get region and device configurations from cfg   
        self.region_cfg = cfg.get("regions", {}).get(self.region_key, {})
        self.dev_cfg = cfg.get("device_types", {}).get(self.type_key, {})
        
        # Get workload parameters
        wl = cfg.get("workload", {})
        self.local_iterations = int(wl.get("local_iterations", 1))
        
        # Get energy model parameters
        em = cfg.get("energy_model", {})
        #self.k_comp = float(em.get("k_comp_J_per_s", 3.0))
        #self.k_comm = float(em.get("k_comm_J_per_s", 1.0))

        per_type_em = (cfg.get("energy_model", {}) or {}).get(self.type_key) or {}
        self.k_comp = float(per_type_em.get("k_comp_J_per_s", 3.0))
        self.k_comm = float(per_type_em.get("k_comm_J_per_s", 1.0))

        # Battery energy (Joules) and plugged state
        self.battery_j = float(self.dev_cfg.get("battery_energy", float("nan")))
        self.battery_left_j = self.battery_j
        self.battery_pct = 1.0
        
        # add robust defaults:
        if not np.isfinite(self.battery_j) or self.battery_j <= 0.0:
            # treat as "no battery tracking": start with a large virtual capacity to avoid NaN/ZeroDiv
            self.battery_j = 1e12
            self.battery_left_j = self.battery_j
            self.battery_pct = 1.0
            
        # Use selection.default_plugged as the default; allow client-specific override via clients.json
        sel_cfg = cfg.get("selection", {}) or {}
        self.battery_threshold_pct = sel_cfg.get("battery_threshold_pct", 0.05)
        self.is_plugged = bool(self.client_entry.get("plugged", sel_cfg.get("default_plugged", True)))

    # Flower low-level Client API -------------------------------------

    def get_properties(self, ins, timeout=None):
        # Return client properties (ID, region, type, and number of local samples)
        props = {
            "cid": self.cid,
            "region": self.region_key,
            "type": self.type_key,
            "n_local": int(self.X.shape[0]),
        }
        return fl.common.PropertiesRes(properties=props)

    def get_parameters(self, ins, timeout=None):
        # Server initializes centroids; client returns an empty parameter set.
        return fl.common.ParametersRes(parameters=ndarrays_to_parameters([]))

    def fit(self, ins, timeout=None):
        """
        Local E-step:
          - Receive current centroids C
          - Compute (sum_mat, count_vec, sse)
          - Simulate train/comm time and energy using config
          - Return sufficient statistics and metrics
        """
        # Receive centroids from server and convert to NumPy array
        nds = parameters_to_ndarrays(ins.parameters)
        assert len(nds) == 1, "Expected a single parameters array: centroids [K,D]"
        C = nds[0].astype(np.float32, copy=False) # Centroids [K,D]

        # Compute cluster statistics: sum of points, count per cluster, and SSE,NMI
        sum_mat, count_vec, sse, nmi = assign_and_summarize(self.X, C)

        # Simulate training and communication times
        n_i = int(self.X.shape[0])
        t_train = simulate_train_time_seconds(self.dev_cfg, n_i, self.local_iterations)
        t_comm = sample_comm_time_seconds(self.region_cfg)
        
        # Calculate energy consumption
        energy_j = energy_from_times(self.k_comp, self.k_comm, t_train, t_comm)
       
        battery_low = bool(self.battery_pct < self.battery_threshold_pct)
        # penalty for selecting low battery client
        if battery_low and not self.is_plugged:  
            t_train = t_train * 5
            t_comm = t_comm *5
            energy_j = energy_j * 5
        
        #calcuate the new battery_pct after this round
        self.battery_left_j = max(self.battery_left_j - energy_j, 0.0)
        self.battery_pct = self.battery_left_j/self.battery_j
        battery_low = bool(self.battery_pct < self.battery_threshold_pct)
        
        # Compose parameters to send back (sum/count)
        params = ndarrays_to_parameters([
            sum_mat.astype(np.float32),    
            count_vec.astype(np.int64), 
        ])
                
        # Collect metrics for reporting
        metrics = {
            "cid": self.cid,
            "region": self.region_key,
            "type": self.type_key,
            "n": n_i,
            "sse": float(sse),
            "nmi": float(nmi),

            # Simulated telemetry
            "train_time_s_sim": float(t_train),
            "comm_time_s_sim": float(t_comm),
            #"round_time_s_sim": float(t_train + t_comm),
            "energy_j_sim": float(energy_j),
            "battery_low": bool(battery_low),
        }

        return fl.common.FitRes(
            status=fl.common.Status(code=fl.common.Code.OK, message=""),
            parameters=params,
            num_examples=n_i,
            metrics=metrics,
        )

    def evaluate(self, ins, timeout=None):
        """
        Compute NMI(local, global) on the full local dataset
        - Unpack global centroids from `ins.parameters`
        - Run assign_and_summarize(self.X, C_global) to get NMI(local, global)
        """
        # Unpack global centroids [K, D]
        nds = parameters_to_ndarrays(ins.parameters)
        assert len(nds) == 1, "Expected a single parameters array: centroids [K,D]"
        C_global = nds[0].astype(np.float32, copy=False)

        # Full-data evaluation: local-vs-global NMI
        _, _, sse, nmi = assign_and_summarize(self.X, C_global)
        n = int(self.X.shape[0])
        
        # Return sse and the scalar NMI for the server to consume
        return fl.common.EvaluateRes(
            status=fl.common.Status(code=fl.common.Code.OK, message=""),
            loss= float(sse),             
            num_examples= n,
            metrics={"cid": self.cid, "n":n, "nmi": float(nmi),  "sse": sse},
        )


# ------------------------------ Main ---------------------------------

def main():
    # Initialize argument parser for command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--cid", default=f"client-{socket.gethostname()}", help="Client ID (CID)")
    parser.add_argument("--partition_npz", required=True, help="Path to client_XXX.npz with key 'X'")
    #parser.add_argument("--config", default="../config/config.yaml", help="Path to config.yaml")
    
    # Define base directory (two levels up from script) and default config paths
    BASE_DIR = Path(__file__).resolve().parents[1]
    DEFAULT_CFG = BASE_DIR / "config" / "config.yaml"
    DEFAULT_CLIENTS = BASE_DIR / "config" / "clients.json"

    parser.add_argument("--config", default=str(DEFAULT_CFG), help="Path to config.yaml")
    parser.add_argument("--clients", default=str(DEFAULT_CLIENTS), help="Path to clients.json")
    
    # Parse command-line arguments
    args = parser.parse_args()

    # Load configs
    cfg = load_yaml(args.config)
    clients = load_clients_json(args.clients)

    # Resolve server address from config
    server_addr = str(cfg.get("server", {}).get("address", "")).strip()
    if not server_addr:
        print("ERROR: server.address missing in config.yaml", file=sys.stderr)
        sys.exit(2)

    # Resolve per-client entry from clients.json
    client_entry = resolve_client_entry(clients, args.cid)

    # Sanity on partition file
    part_path = str(Path(args.partition_npz).expanduser().resolve())
    if not Path(part_path).exists():
        print(f"ERROR: partition file not found: {part_path}", file=sys.stderr)
        sys.exit(2)

    # Instantiate KMeansClient with provided arguments
    str_client_id = str(client_entry.get("id")).strip()
    client_id = None
    try:
        client_id = int(str_client_id)
    except (TypeError, ValueError):
        client_id = None  # invalid id in json, ignore

    input_client_id = cid_to_index(args.cid)
        
    if (client_id is None) or (client_id != input_client_id):
        print(f"ERROR: client_id is wrong: {str_client_id}", file=sys.stderr)
        sys.exit(2)
    
    client = KMeansClient(str_client_id, part_path, cfg, client_entry)

    # Start Flower client and connect to server
    print(f"[Client {args.cid}] Connecting to {server_addr} ...")
    fl.client.start_client(server_address=server_addr, client=client)

if __name__ == "__main__":
    main()
