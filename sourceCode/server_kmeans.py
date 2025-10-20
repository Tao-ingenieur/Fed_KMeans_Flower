#!/usr/bin/env python3
# Federated K-means server (Flower Strategy) with full/random/adaptive client selection.
# Reads ALL runtime settings from config.yaml (no clients.json on server side).

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
#from sklearn.metrics import normalized_mutual_info_score

import os
#import re
import sys
import math
import numpy as np
import flwr as fl
import yaml
from flwr.common import Parameters
from flwr.server.client_manager import ClientManager
from flwr.common import EvaluateIns

# -------------------------- I/O helpers --------------------------

def load_yaml(path: str) -> Dict[str, Any]:
    # Convert path to absolute, resolving ~, and check if file exists
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"config.yaml not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        # Read and parse YAML file into a dictionary
        return yaml.safe_load(f)

def make_run_dir(base: Path) -> Path:
    """Create a unique run directory like kmeans-YYYYMMDD-HHMMSS and a subdir for clients."""
    d = base / f"kmeans-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    (d / "clients").mkdir(parents=True, exist_ok=True)
    # Create subdirectory 'clients' within it, allowing existing directories
    return d

def append_row_csv(csv_path: Path, header: List[str], row: List[Any]) -> None:
    """Append one row to CSV; write header first if file not exists."""
    exists = csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            # Write header if file is newly created
            w.writerow(header)
        # Append the provided row    
        w.writerow(row)


def cid_to_index(cid: str) -> int:
    """
    Convert a numeric CID string (e.g., "7", " 12 ") to a positive int index.
    Returns 0 on error (invalid, empty, or non-positive).
    """
    if cid is None:
        print("ERROR: cid is None", file=sys.stderr)
        return 0

    s = str(cid).strip()
    if not s:
        print("ERROR: cid is empty/blank", file=sys.stderr)
        return 0

    try:
        cid_int = int(s)
    except (TypeError, ValueError):
        print(f"ERROR: invalid cid {cid!r}", file=sys.stderr)  # 
        return 0

    if cid_int <= 0:
        print(f"ERROR: cid must be positive, got {cid_int}", file=sys.stderr)
        return 0

    return cid_int


import math
import numpy as np
from typing import List, Optional

# Normalize known times/energies to [0,1]
def normalize(vals: List[Optional[float]]) -> List[Optional[float]]:
    """
    ECDF normalization to [0,1]:
        {x}_i = (1/n) * sum_j I{x_j <= x_i}

    - None/NaN/Inf -> None
    - Ties receive the same normalized value
    - If all known values are equal, returns 0.5 for them (degenerate case)
    """
    # indices of finite values
    valid_idx = [i for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
    out: List[Optional[float]] = [None] * len(vals)
    if not valid_idx:
        return out

    x = np.array([vals[i] for i in valid_idx], dtype=np.float64)
    n = x.size

    # degenerate: all equal
    if np.ptp(x) <= 1e-12:  # same as (max-min)
        for i in valid_idx:
            out[i] = 0.5
        return out

    # ECDF with <= : counts of values <= x_i
    xs = np.sort(x)
    counts_le = np.searchsorted(xs, x, side="right")
    z = counts_le / n  # in {1/n, 2/n, ..., 1}
    z = np.clip(z, 0.0, 1.0)  # numeric safety

    # write back
    for j, i in enumerate(valid_idx):
        out[i] = float(z[j])
    return out


# Normalize known times/energies to [0,1]
#If no valid values exist, return 0.5 for known clients, None for unknown.
# def normalize(vals: List[Optional[float]]) -> List[Optional[float]]:
#     """Normalize known values to [0,1]; unknowns (None/NaN/inf) stay None.
#     If no valid known values exist (all unknown), return None for all.
#     If all known values are (almost) equal, return 0.5 for known, None for unknown.
#     """
#     # keep only finite knowns
#     known = [v for v in vals if (v is not None and math.isfinite(v))]
#     if not known:
#         # no known values at all -> all None
#         return [None for _ in vals]

#     vmin, vmax = min(known), max(known)
#     if abs(vmax - vmin) <= 1e-12:
#         # degenerate range -> 0.5 for known, None for unknown
#         return [0.5 if (v is not None and math.isfinite(v)) else None for v in vals]

#     scale = 1.0 / (vmax - vmin)
#     out: List[Optional[float]] = []
#     for v in vals:
#         if v is None or not math.isfinite(v):
#             out.append(None)
#         else:
#             x = (v - vmin) * scale
#             # optional clamp
#             if x < 0.0: x = 0.0
#             elif x > 1.0: x = 1.0
#             out.append(x)
#     return out

#Return True if ΔMSDC spread (max-min) is too small; skip Δ this round.
def delta_too_small(
    deltas: List[Optional[float]],
    abs_thr: float = 0.1,  # raw Δ units (SSE/N),0.1
    trim: int = 1,
    min_known: int = 5,
) -> bool:
    
    vals = [max(0.0, float(d)) for d in deltas if (d is not None and np.isfinite(d))]
    if len(vals) < min_known:
        return True
    vals.sort()
    core = vals[trim: len(vals)-trim] if len(vals) >= 2*trim+1 else vals
    if not core:
        return True
    spread = core[-1] - core[0]  # max - min
    return spread <= abs_thr
        
# -------------------------- Flower param conversions --------------------------

# Convert Flower Parameters object to a list of NumPy arrays
def parameters_to_ndarrays(parameters: fl.common.Parameters) -> List[np.ndarray]:
    return fl.common.parameters_to_ndarrays(parameters)  # type: ignore

# Convert a list of NumPy arrays to a Flower Parameters object
def ndarrays_to_parameters(ndarrays: List[np.ndarray]) -> fl.common.Parameters:
    return fl.common.ndarrays_to_parameters(ndarrays)  # type: ignore


# -------------------------- Strategy --------------------------

class FedKMeans(fl.server.strategy.Strategy):
    """
    Federated K-means with three selection modes:
      - full:   select all available (subject to min_fit_clients)
      - random: sample a fraction of available
      - adaptive: adpative client selection
    """

    def __init__(
        self,
        k: int,
        dim: int,
        fraction_fit: float,
        min_fit_clients: int,
        min_available_clients: int,
        rounds: int,
        run_dir: Path,
        clients_number: int,
        init_seed: int = 42,
        startup_wait_s: float = 60.0,
        per_round_wait_s: float = 15.0,
        selection_mode: str = "random",   # "full" | "random" | "adaptive"
        adaptive_weight1: float = 0.6,
        adaptive_weight2: float = 0.4,
        adaptive_fairness: int = 0,
        adaptive_score_method:str = "sse",
        ema_decay: float = 0.9,
    ):
        """
        Initialize the FedKMeans strategy with configuration parameters.

        Args:
            k: Number of clusters for K-means.
            dim: Feature dimension of data (e.g., 784 for flattened MNIST images).
            fraction_fit: Fraction of available clients to sample per round (0 to 1).
            min_fit_clients: Minimum number of clients required for training in a round.
            min_available_clients: Minimum number of clients that must be online.
            rounds: Total number of federated learning rounds.
            run_dir: Directory for saving server and client logs.
            clients_number: client numbers
            init_seed: Random seed for centroid initialization and client selection.
            startup_wait_s: Time to wait for clients in the first round.
            per_round_wait_s: Time to wait for clients in subsequent rounds.
            selection_mode: Client selection mode ("full", "random", or "adaptive").
            adaptive_weight1: adaptive Weight 1.
            adaptive_weight2: adaptive Weight 2.
            adaptive_fairness:  rounds or slots reserved for FAIRNESS exploration
            ema_decay: Decay factor for EMA of time/energy metrics (0 < ema_decay < 1).
        """        
        # Core config
        self.k = int(k)
        self.dim = int(dim)
        self.fraction_fit = float(fraction_fit)
        self.min_fit_clients = int(min_fit_clients)
        self.min_available_clients = int(min_available_clients)
        self.rounds = int(rounds)
        self.run_dir = run_dir
        self.clients_number = int(clients_number)

        # Wait budgets (longer at round 1)
        self.startup_wait_s = float(startup_wait_s)
        self.per_round_wait_s = float(per_round_wait_s)

        # Selection config
        self.selection_mode = selection_mode.lower()
        assert self.selection_mode in {"full", "random", "adaptive"}, "Invalid selection_mode"
        
        # sum of weights is 1
        self.adapt_weight1 = float(adaptive_weight1)
        self.adapt_weight2 = float(adaptive_weight2)

        self.adaptive_fairness = int(adaptive_fairness)
        self.adaptive_score_method = str(adaptive_score_method)
        self.ema_decay = float(ema_decay)

        # RNG for adaptive/random
        # Random number generator for client selection and centroid initialization
        self._rng = np.random.default_rng(init_seed)

        #record seen time for each client 
        self.client_seen = np.zeros(self.clients_number, dtype=np.int32)
        
        # maps ClientProxy -> logical client index (1..N)
        self.proxy_last_idx = {}  
        
        #record MSDC/nmi/centroid for each client
        #MSDC:Mean Squared Distance to Centroid.
        self.client_last_seen_msdc = np.full(self.clients_number, np.nan, dtype=np.float64)
        self.client_delta_msdc     = np.full(self.clients_number, np.nan, dtype=np.float64)
        self.client_last_seen_nmi = np.zeros(self.clients_number, dtype=np.float64)
        self.client_last_seen_centroid = np.full((self.clients_number, self.k, self.dim), np.nan, dtype=np.float32)
        
        #record last seen enegy/rtime/batery status for each client
        self.client_last_seen_energy = np.zeros(self.clients_number, dtype=np.float64)
        self.client_last_seen_rtime = np.zeros(self.clients_number, dtype=np.float64)
        self.client_last_seen_battery_low = np.zeros(self.clients_number, dtype=bool)
        #record enegy return of one round 
        #self.client_last_round_energy = np.zeros(self.clients_number, dtype=np.float64)
          
        # Initial centroids [K, D]
        # Initialize centroids uniformly in [0,1)
        self.centroids = self._rng.random((self.k, self.dim), dtype=np.float32)
        
        # record all centroids
        self.centroid_log: List[np.ndarray] = []
        
        # Server-side logging for each fit round
        self.server_csv = run_dir / "server_fit_round.csv"
        self.server_header = [
            "round",
            "num_sampled",
            "num_returned",
            "avg_sse",
            "avg_nmi",
            "avg_client_rtime",
            "round_time_s",
            "sum_energy_j",
        ]
        
         # Server-side logging for each evaluation round
        self.server_NMI_csv = run_dir / "server_evaluate_round.csv"
        self.server_NMI_header = ["round", "num_clients", "avg_nmi", "avg_sse"]
        
        # client logging for each evaluation round
        self.client_NMI_csv = run_dir / "client_evaluate_round.csv"
        self.client_NMI_header = (
            ["round", "num_clients"] + [f"nmi_c{i+1}" for i in range(self.clients_number)]
        )


        # Debug candidate-score CSV (one row per candidate per round, top-N)
        self.cand_scores_csv = run_dir / "debug_candidate_scores.csv"
        self.cand_scores_header = ["round", "scored_len","rank", "cid", "seen", "nmi", "energy", "rtime", "score"]

        self.round_idx = 0
        self.last_avg_sse = 0.0
        self.last_avg_nmi = 0.0
        # Number of clients planned to sample
        self.planned_sample_size = 0  # set in configure_fit
        # Start time of current round
        self._round_t0: Optional[float] = None

        # Per-client history for adaptive selection (EMA of time etc)
        # Dictionary to store client history for adaptive selection
        self.client_hist: Dict[str, Dict[str, float]] = {}  # cid -> {"ema_time":...}

    # ---------- small helpers ----------

    def _wait_for(self, client_manager: ClientManager, need_at_least: int, timeout_s: float) -> bool:
        """Block up to timeout_s until at least `need_at_least` clients are available."""
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            n = client_manager.num_available() # Check number of online clients
            if n >= need_at_least:
                return True # Enough clients are available
            time.sleep(0.5) # Wait briefly before checking again
        # Final check after timeout    
        return client_manager.num_available() >= need_at_least
    
    #Calculate the number of clients to sample for the current round.
    def _desired_sample_size(self, num_available: int) -> int:

        if self.selection_mode == "full":
            # In full mode, try to use all available (but not below min_fit_clients)
            #return num_available if num_available >= self.min_fit_clients else 0
            # another option, skip self.min_fit_clients
            return num_available

        # Random or adaptive mode: sample a fraction of available clients
        want = int(np.ceil(self.fraction_fit * num_available))
        # Ensure at least min_fit_clients, but never exceed num_available
        return min(num_available, max(self.min_fit_clients, want))

    def _list_available_clients(self, client_manager: ClientManager) -> List[Any]:
        """Return a list of ClientProxy that are currently available."""
        # Check if client_manager has an 'all' method (newer Flower versions)
        all_map = getattr(client_manager, "all", None)
        if callable(all_map):
            d = client_manager.all() # Get dictionary of all clients
            return list(d.values()) # Convert to list of ClientProxy objects
        # Fallback for older Flower versions
        n = client_manager.num_available()
        if n <= 0:
            return [] # No clients available
        # Sample all available clients (min_num_clients=0 to avoid blocking)
        return client_manager.sample(num_clients=n, min_num_clients=0)



    def _select_random(self, avail: List[Any], k: int) -> List[Any]:
        """Uniform random selection of k clients from avail (without replacement)."""
        if k >= len(avail):
            # Select all if k exceeds available clients
            return list(avail)
        # Use NumPy's random choice for sampling without replacement
        idx = self._rng.choice(len(avail), size=k, replace=False)
        # Return selected clients
        return [avail[i] for i in idx]

    #Return (cid, seen, nmi, energy, rtime) for a client proxy.
    def _extract_client_metrics(self, c):
        #cid = getattr(c, "cid", None) or getattr(c, "cid_internal", None) or "unknown"
        #cid = getattr(c, "cid", None)
        seen = nmi = energy = rtime = float("nan")

        #cid_int = cid_to_index(cid)
        cid_int = self.proxy_last_idx.get(c, None)
        if cid_int is not None and 1 <= cid_int <= self.clients_number:
            seen   = int(self.client_seen[cid_int - 1])
            nmi    = float(self.client_last_seen_nmi[cid_int - 1])
            energy = float(self.client_last_seen_energy[cid_int - 1])
            rtime = float(self.client_last_seen_rtime[cid_int - 1])
            
        return cid_int, seen, nmi, energy, rtime

    def _log_candidate_scores(self, server_round: int, scored: List[tuple], top_k: int = 12, print_top: int = 0):
        """
        scored: list of (score, client) in the exact order you will use to select (already sorted desc).
        We log top_k into CSV, and print top `print_top` to stdout.
        """
        
        scored_len = len(scored)
        k = min(top_k, scored_len)
        for rank in range(k):
            score, c = scored[rank]
            cid_int, seen, nmi, energy, rtime = self._extract_client_metrics(c)
            safe_cid = ("" if cid_int is None else cid_int)
            row = [
                int(server_round),
                int(scored_len),
                int(rank + 1),
                safe_cid,
                ("" if (seen is None or np.isnan(seen)) else int(seen)),
                ("" if np.isnan(nmi) else float(nmi)),
                ("" if np.isnan(energy) else float(energy)),
                ("" if np.isnan(rtime) else float(rtime)),
                float(score),
            ]
            append_row_csv(self.cand_scores_csv, self.cand_scores_header, row)

        #print
        pt = min(print_top, len(scored))
        if pt > 0:
            lines = []
            lines.append(f"[Round {server_round}] Top-{pt} candidates (rank, cid, seen, nmi, energy, rtime, score):")
            for rank in range(pt):
                score, c = scored[rank]
                cid_int, seen, nmi, energy, rtime = self._extract_client_metrics(c)
                lines.append(
                    f"  #{rank+1:<2}  {cid_int:<6}  seen={seen:<3}  "
                    f"nmi={'' if np.isnan(nmi) else f'{nmi:.3f}':>6}  "
                    f"E={'' if np.isnan(energy) else f'{energy:.3f}':>7}  "
                    f"T={'' if np.isnan(rtime) else f'{rtime:.3f}':>6}  "
                    f"score={score:.4f}"
                )
            print("\n".join(lines))

    def _adaptive_scores_nmi(self, avail: List[Any]) -> List[Tuple[float, Any]]:
        """
        Compute scores for available clients based on NMI and rtime/energy.
        Higher scores are better.
        Normalized values are scaled to [0, 1] based on known clients' min/max.

        Args:
            avail: List of available ClientProxy objects.

        Returns:
            List[Tuple[float, Any]]: List of (score, ClientProxy) pairs, sorted by score (descending).
        """
        if not avail:
            return []

        # When many clients have equal scores (e.g., same NMI/energy early on),
        # Python's sort is stable and would otherwise keep returning the same first K.
        # Shuffling the candidate list before scoring prevents "fixed-order lock-in"
        self._rng.shuffle(avail) 
         
        # Gather aligned lists 
        seen_list, nmi_list, rtime_list, energy_list = [], [], [], []
        #cids: List[str] = []
        for c in avail:
            # Extract client ID, handling different Flower versions
            #cid = getattr(c, "cid", None) or getattr(c, "cid_internal", "unknown")
            #cid = getattr(c, "cid", None) 
            #cids.append(cid)

            # get client's NMI and energy
            #cid_int = cid_to_index(cid)
            cid_int = self.proxy_last_idx.get(c, None)
            
            if cid_int is not None and 1 <= cid_int <= self.clients_number:  
                seen_num = self.client_seen[cid_int - 1]
                seen_list.append(seen_num)
                nmi= self.client_last_seen_nmi[cid_int - 1]
                nmi_list.append(nmi)
                energy = self.client_last_seen_energy[cid_int - 1]
                energy_list.append(energy)
                rtime = self.client_last_seen_rtime[cid_int - 1]
                rtime_list.append(rtime)
                
            else:
                seen_list.append(None)
                nmi_list.append(None)  
                energy_list.append(None)
                rtime_list.append(None)  

        # Energy needs normalization; NMI is already in [0,1]
        n_norm = nmi_list
        #n_norm = normalize(nmi_list)
        e_norm = normalize(energy_list)
        r_norm = normalize(rtime_list)

        scores: List[Tuple[float, Any]] = []
        for i, c in enumerate(avail):
            # Default to 1 if nmi unknown, maybe wrong cid
            nmi_n = n_norm[i] if n_norm[i] is not None else 1.0
            # Clip to [0,1] for safety
            nmi_n = float(np.clip(nmi_n, 0.0, 1.0))

            # Default to 1 if energy unknown,maybe wrong cid
            ene_n = e_norm[i] if e_norm[i] is not None else 1.0

            # Default to 1 if rtime unknown,maybe wrong cid
            rtime_n = r_norm[i] if r_norm[i] is not None else 1.0
                                  
            seen_n = seen_list[i]
            w_e = self.adapt_weight1 
            w_t = self.adapt_weight2 
                    
            if seen_n is None:
                score = -1 #skip, maybe wrong cid
            else: 
                # Fast lane for low NMI (high information gain)        
                if (nmi_n < 0.75): # low NMI
                    if(seen_n < 20):
                        score = 1.0 - nmi_n
                    else:
                        score = -1        
                    #score = 1.0 - 0.1 * self._rng.random()          
                else:
                    # Weighted sum: (higher is better)
                    # prefer low NMI (1 - nmi_n) and low energy/rtime 
                    score = 1 - nmi_n -  w_e * ene_n - w_t *rtime_n
        
            scores.append((score, c))
        # Sort by score (higher is better)    
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores


    def _adaptive_scores_sse(self, avail: List[Any]) -> List[Tuple[float, Any]]:
        """
        Compute scores for available clients based on sse/msdc and rtime/energy.
        Higher scores are better.
        Normalized values are scaled to [0, 1] based on known clients' min/max.

        Args:
            avail: List of available ClientProxy objects.

        Returns:
            List[Tuple[float, Any]]: List of (score, ClientProxy) pairs, sorted by score (descending).
        """
        if not avail:
            return []

        # When many clients have equal scores (e.g., same NMI/energy early on),
        # Python's sort is stable and would otherwise keep returning the same first K.
        # Shuffling the candidate list before scoring prevents "fixed-order lock-in"
        self._rng.shuffle(avail) 
         
        # Gather aligned lists 
        # Mean Squared Distance to Centroid.
        seen_list, delta_msdc_list, rtime_list, energy_list = [], [], [], []
        #cids: List[str] = []
        for c in avail:
            # Extract client ID, handling different Flower versions
            #cid = getattr(c, "cid", None) or getattr(c, "cid_internal", "unknown")
            #cid = getattr(c, "cid", None)
            #cids.append(cid)

            # get client's NMI and energy
            #cid_int = cid_to_index(cid)
            cid_int = self.proxy_last_idx.get(c, None)
            if cid_int is not None and 1 <= cid_int <= self.clients_number:  
                seen_num = self.client_seen[cid_int - 1]
                seen_list.append(seen_num)
                delta_msdc = self.client_delta_msdc[cid_int - 1]
                delta_msdc_list.append(delta_msdc)
                energy = self.client_last_seen_energy[cid_int - 1]
                energy_list.append(energy)
                rtime = self.client_last_seen_rtime[cid_int - 1]
                rtime_list.append(rtime)
                
            else:
                seen_list.append(None)
                delta_msdc_list.append(None)  
                energy_list.append(None)
                rtime_list.append(None)  

        # normalization 
        m_norm = normalize(delta_msdc_list)
        e_norm = normalize(energy_list)
        r_norm = normalize(rtime_list)
        skip_delta_msdc_flag = delta_too_small(delta_msdc_list)

        scores: List[Tuple[float, Any]] = []
        for i, c in enumerate(avail):
            # Default to 0 if delta_msdc_n unknown, maybe wrong cid
            delta_msdc_n = m_norm[i] if m_norm[i] is not None else 0.0
            # Clip to [0,1] for safety
            delta_msdc_n = float(np.clip(delta_msdc_n, 0.0, 1.0))

            # Default to 1 if energy unknown,maybe wrong cid
            ene_n = e_norm[i] if e_norm[i] is not None else 1.0

            # Default to 1 if rtime unknown,maybe wrong cid
            rtime_n = r_norm[i] if r_norm[i] is not None else 1.0
                                  
            seen_n = seen_list[i]
            if seen_n is None:
                score = 0.0 #skip, maybe wrong cid
            else:        
                #if skip_delta_msdc_flag:
                if self.last_avg_sse < 41:    
                    # prefer low energy/rtime                
                    score =  - self.adapt_weight1 * ene_n - self.adapt_weight2 * rtime_n
                else:
                    # delta msdc is more important
                    # still add a small rtime penalty to avoid extremely costly client    
                    #score = delta_msdc_n - 0.1 * rtime_n
                    score = delta_msdc_n
            scores.append((score, c))
        # Sort by score (higher is better)    
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores


    #Filter out clients with low battery based on self.client_last_seen_battery_low.
    def _remove_low_battery(self, avail: List[Any]) -> List[Any]:
        high_batt = []
        low_count = 0
        for c in avail:
            cid_int = self.proxy_last_idx.get(c, None)
            if cid_int is not None and 1 <= cid_int <= self.clients_number:
                if self.client_last_seen_battery_low[cid_int - 1]:
                    low_count += 1
                    continue
            high_batt.append(c)

        if low_count > 0:
            print(f"[Server] Skipped {low_count} low-battery clients this round")

        if len(high_batt) < self.min_fit_clients:
            print(f"[WARN] Only {len(high_batt)} clients above battery threshold "
                f"(min_fit_clients={self.min_fit_clients}).")

            # add more clients even low battery
            if avail and len(high_batt) < self.min_fit_clients:
                need = self.min_fit_clients - len(high_batt)
                for c in avail:
                    if c not in high_batt and need > 0:
                        high_batt.append(c)
                        need -= 1

        return high_batt
        
    def _select_adaptive(self, avail, sample_size, server_round) -> List[Any]:
        """
        Args:
            avail (List[Any]): List of available ClientProxy objects.
            sample_size (int): Desired number of clients to select.

        Returns:
            List[Any]: List of selected ClientProxy objects, with length <= sample_size.
        """
        input_num_avail = len(avail)
        # Handle edge cases: empty pool or invalid sample size
        if input_num_avail <= 0 or sample_size <= 0:
            return []

        # remove low-battery clients
        new_avail = self._remove_low_battery(avail)
        num_avail = len(new_avail)

        # If requires more clients than available, return all clients
        if sample_size >= num_avail:
            print(f"[Server] Required Clients ({sample_size}) exceeds available clients ({num_avail}), selecting all")
            return list(new_avail)

        if server_round == 1:
            # first round: query all
            return list(new_avail)

        # Main scoring
        if self.adaptive_score_method == "nmi":
             # sorted by score (higher = better)
            scored_clients = self._adaptive_scores_nmi(new_avail) 
        else:
            #sse
            scored_clients = self._adaptive_scores_sse(new_avail)

        # record for debug purpose
        self._log_candidate_scores(server_round, scored_clients, top_k=12, print_top=6)
        
        # Select top sample_size clients
        selected_clients = [c for _, c in scored_clients[:sample_size]]

        return selected_clients


    # ---------- Strategy API ----------

    def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
        """Provide initial centroids to broadcast to clients (called before round 1)."""
        #client_manager: Flower ClientManager (unused here).
        
        #no need to record round 0 centroid,since it is random
        #self.centroid_log.append(self.centroids.copy())
        
        # Send copy of centroids to avoid modification
        return ndarrays_to_parameters([self.centroids.copy()])

    def configure_fit(self, server_round, parameters, client_manager):
        """
        Select clients (full/random/adaptive) and send them the current centroids.

        Args:
            server_round: Current round number.
            parameters: Current global parameters (centroids).
            client_manager: Flower ClientManager to query available clients.

        Returns:
            List[Tuple[ClientProxy, FitIns]]: List of (client, FitIns) pairs to train, 
            where FitIns contains centroids.
        """
        
        # Record start time of the round
        self._round_t0 = time.time()

        # Wait for enough clients to be online
        wait_budget = self.startup_wait_s if self.round_idx == 0 else self.per_round_wait_s
        ok = self._wait_for(client_manager, self.min_available_clients, wait_budget)
        if not ok:
            self.planned_sample_size = 0
            return []
        
        # Get list of available clients
        avail = self._list_available_clients(client_manager)
        num_avail = len(avail)
        if num_avail <= 0:
            self.planned_sample_size = 0
            return []

        # Determine number of clients to sample
        sample_size = self._desired_sample_size(num_avail)
        self.planned_sample_size = sample_size
        
        # Determine number of clients to sample
        if self.selection_mode == "full":
        #if self.selection_mode == "full" or self.round_idx == self.rounds - 1:
            # In the final round,use all available clients to calculate SSE/NMI
            selected = avail
            #self.planned_sample_size = num_avail
        elif self.selection_mode == "random":
            selected = self._select_random(avail, sample_size)
        elif self.selection_mode == "adaptive":
            selected = self._select_adaptive(avail, sample_size, server_round)
        else:
            raise ValueError(f"Invalid selection_mode: {self.selection_mode}")
        
        # Optional: update planned_sample_size after selection
        # This makes the logged "planned" size consistent with the actual
        # number of clients selected (len(selected)), especially when
        # num_available < min_fit_clients.
 
        # self.planned_sample_size = len(selected)
            
        # Prepare FitIns with current centroids
        fit_ins = fl.common.FitIns(
            ndarrays_to_parameters([self.centroids.copy()]),
            config={},  # optional per-round config
        )
        # Return list of (client, FitIns) pairs
        return [(c, fit_ins) for c in selected]

    def aggregate_fit(self, server_round, results, failures):
        """
        Aggregate client results to update global centroids and log metrics.

        Args:
            server_round: Current round number.
            results: List of (ClientProxy, FitRes) pairs from clients.
            failures: List of failed client results (unused here).

        Returns:
            Tuple[Parameters, Dict[str, float]]: Updated centroids and round metrics 
            (avg_sse, round_time_s, sum_energy_j).
        """
        self.round_idx += 1

        if self.selection_mode == "adaptive":
            #the first round is for query purpose, so no record
            server_round = max(server_round-1,0) 
        
        # Handle case where no clients returned results
        if not results:
            if server_round > 0:
                round_time_s = 0.0 if self._round_t0 is None else (time.time() - self._round_t0)
                # columns: [round, planned, returned, avg_sse, avg_nmi, avg_client_rtime, round_time_s, total_energy]
                append_row_csv(
                    self.server_csv,
                    self.server_header,
                    [server_round, self.planned_sample_size, 0,
                    f"{0.0:.6f}",          # avg_sse
                    f"{0.0:.6f}", # avg_nmi (no data)
                    f"{float('nan'):.3f}", # avg_client_rtime (no data)
                    f"{round_time_s:.3f}",
                    f"{0.0:.3f}"]          # total_energy
                )
            return ndarrays_to_parameters([self.centroids.copy()]), {}
        
        # Initialize aggregates for global sums and counts 
        K, D = self.k, self.dim
        # Sum of points per cluster
        global_sum = np.zeros((K, D), dtype=np.float64)
        # Count of points per cluster
        global_cnt = np.zeros((K,), dtype=np.int64)

        total_sse = 0.0 # Total sum of squared errors
        total_nmi = 0.0 # Total sum of NMI
        total_n = 0 # Total number of points
        total_rtime = 0.0
        total_energy = 0.0 # Total energy consumption

        
        # Update EMA for a metric: ema = decay * old + (1 - decay) * new.
        def _ema_update(old: Optional[float], now: float) -> float:
            if old is None:
                return now
            return self.ema_decay * old + (1.0 - self.ema_decay) * now
        
        # Simulated round duration proxy = max per-client (train+comm)
        max_simulated_time_per_round = 0
        

        # Process each client's results
        for client, fit_res in results:
            # Extract sum_mat and count_vec
            nds = parameters_to_ndarrays(fit_res.parameters)
            if len(nds) < 2:
                continue
            # Sum of points per cluster [K, D]
            sum_mat = nds[0].astype(np.float64)
            # Count of points per cluster [K]
            cnt_vec = nds[1].astype(np.int64)
            # Aggregate global sum
            global_sum += sum_mat
            # Aggregate global count
            global_cnt += cnt_vec
            
            # Extract metrics from client
            m = fit_res.metrics or {}
    
            # Required-ish metrics (default to 0.0 if missing)
            cid = m.get("cid", None)  
            n    = int(m.get("n", 0))         
            sse  = float(m.get("sse", 0.0))
            nmi  = float(m.get("nmi", 0.0))
            time_tr = float(m.get("train_time_s_sim", 0.0))
            time_cm = float(m.get("comm_time_s_sim", 0.0))
            energy  = float(m.get("energy_j_sim", 0.0))
            battery_low = bool(m.get("battery_low", False))

            # Total round time for this client (train + comm)
            rtime = time_tr + time_cm
            max_simulated_time_per_round = max(max_simulated_time_per_round, rtime)
            total_rtime += rtime
            
            total_sse += sse
            total_nmi += nmi
            total_n += n
            total_energy += energy    
             
            if server_round > 0:  
                # Log client metrics to per-client CSV
                append_row_csv(
                    self.run_dir / "clients" / f"{cid}.csv",
                    header=["round", "n", "sse", "nmi", "round_time_s", "energy_j","battery_low"],
                    row=[server_round, n, f"{sse:.6f}", f"{nmi:.6f}", f"{rtime:.3f}", f"{energy:.3f}", battery_low],
                )
            
            # get cid_int
            cid_int = cid_to_index(cid)
            # update parameters
            if 1 <= cid_int <= self.clients_number: 
                # update client seen counts
                self.client_seen[cid_int - 1] = self.client_seen[cid_int - 1] + 1
                # update client's last seen NMI - now done in aggregate_evaluate()
                #if (0.0 <= nmi <= 1.0):  
                #    self.client_last_seen_nmi[cid_int - 1] = nmi
                
                #record client's returned cid
                prev = self.proxy_last_idx.get(client, None)
                self.proxy_last_idx[client] = cid_int
                if prev is not None and prev != cid_int:
                    srv_cid = getattr(client, "cid", None) 
                    print(
                        f"WARNING: proxy mapping changed: idx {prev} -> {cid_int} "
                        f"(server_cid={srv_cid!r}, metrics_cid={cid!r})",
                        file=sys.stderr,
                    )
        
                # update client's last seen centroid, maybe useful in th future
                client_centroids = self.client_last_seen_centroid[cid_int - 1].copy()
                client_nz = cnt_vec > 0 # Identify non-empty clusters
                if np.any(client_nz):
                    client_centroids[client_nz] = (sum_mat[client_nz] / cnt_vec[client_nz, None]).astype(np.float32)           
                self.client_last_seen_centroid[cid_int - 1] = client_centroids
    
                # update client's last seen energy/rtime/battery status
                self.client_last_seen_energy[cid_int - 1] = energy
                self.client_last_seen_rtime[cid_int - 1] = rtime
                self.client_last_seen_battery_low[cid_int - 1] = battery_low
                           
            # Update EMA history (for adaptive mode)
            h = self.client_hist.get(cid, {})
            h["ema_train_time"] = _ema_update(h.get("ema_train_time"), time_tr)
            h["ema_comm_time"] = _ema_update(h.get("ema_comm_time"), time_cm)
            #h["energy"] = _ema_update(h.get("energy"), energy)  
            #h["seen"] = h.get("seen", 0) + 1
            self.client_hist[cid] = h

        # Update centroids using only non-empty clusters
        new_centroids = self.centroids.copy() # Preserve old centroids
        nz = global_cnt > 0 # Identify non-empty clusters
        if np.any(nz):
            new_centroids[nz] = (global_sum[nz] / global_cnt[nz, None]).astype(np.float32)
        self.centroids = new_centroids
        
        # Compute round metrics
        # Average SSE per point
        avg_sse = (total_sse / max(total_n, 1)) if total_n > 0 else 0.0
        #self.last_avg_sse = float(avg_sse)
        
        #average nmi per round
        #avg_nmi = float(self.client_last_seen_nmi.mean())
        num_return_clients = len(results)
        # this avg_nmi is from client at fit stage,not the avg_nmi at evaluate stage
        avg_nmi = (total_nmi / num_return_clients) if num_return_clients > 0 else 0.0
        self.last_avg_nmi = avg_nmi
        
        #average client traintime+commu time
        avg_client_rtime = (total_rtime / num_return_clients) if num_return_clients > 0 else 0.0
           
        # Choose which "round time" to log
        #option a : the real time on server
        #round_time_s = 0.0 if self._round_t0 is None else (time.time() - self._round_t0)
        #option b: Simulated round duration ,max per-client (train+comm)
        round_time_s =  max_simulated_time_per_round
                        
        # Log server metrics to 
        if server_round > 0:
            append_row_csv(
                self.server_csv,
                self.server_header,
                [
                    #self.round_idx,
                    server_round,
                    self.planned_sample_size,
                    num_return_clients,
                    f"{avg_sse:.6f}",
                    f"{avg_nmi:.6f}", 
                    f"{avg_client_rtime:.3f}",                     
                    f"{round_time_s:.3f}",
                    f"{total_energy:.3f}",
                ],
            )

        # record this round centroid
        if server_round > 0:
            self.centroid_log.append(self.centroids.copy())
        
        # Since no further analysis is performed after start_server(),
        # we simply return the updated centroids without extra metrics.
        return ndarrays_to_parameters([self.centroids.copy()]), {}
    
        # return ndarrays_to_parameters([self.centroids.copy()]), {
        #     "avg_sse": self.last_avg_sse,
        #     "round_time_s": round_time_s,
        #     "sum_energy_j": total_energy,
        # }

    def configure_evaluate(self, server_round, parameters, client_manager):
        """
        Broadcast current global parameters (centroids) to ALL available clients.
        No extra config; clients should return metrics['nmi'].
        """
        # Get list of available clients
        avail = self._list_available_clients(client_manager)
        num_avail = len(avail)
        if num_avail <= 0:
            self.planned_sample_size = 0
            return []

        # Pack current centroids
        eval_ins = EvaluateIns(
            parameters=ndarrays_to_parameters([self.centroids.copy()]),
            config={}
        )
        return [(c, eval_ins) for c in avail]
        #return []

    def aggregate_evaluate(self, server_round, results, failures):
        """
        Aggregate per-client SSE and n to compute global MSDC = sum(SSE)/sum(n).
        """
        
        N = int(self.clients_number)
        nmi_vec = np.full(N, np.nan, dtype=np.float64)  
        
        updated = 0
        total_sse = 0.0 # Total sum of squared errors
        total_n = 0 # Total number of samples
        
        for client, eval_res in results:
            
            m = eval_res.metrics or {}
            
            cid = m.get("cid", None)  
            cid_int = cid_to_index(cid)
            if not (1 <= cid_int <= N):
                continue

            #record client's returned cid
            prev = self.proxy_last_idx.get(client, None)
            self.proxy_last_idx[client] = cid_int
            if prev is not None and prev != cid_int:
                srv_cid = getattr(client, "cid", None) 
                print(
                    f"WARNING: proxy mapping changed: idx {prev} -> {cid_int} "
                    f"(server_cid={srv_cid!r}, metrics_cid={cid!r})",
                    file=sys.stderr,
                )        
            
            i = cid_int - 1
            
            # Read required metrics strictly from metrics dict
            n_i  = m.get("n", 0)
            sse_i = m.get("sse", np.nan)
            nmi   = m.get("nmi", np.nan)

            # Robust casts
            try:
                n_i = int(n_i)
            except (TypeError, ValueError):
                n_i = 0
            try:
                sse_i = float(sse_i)
            except (TypeError, ValueError):
                sse_i = np.nan
            try:
                nmi = float(nmi)
            except (TypeError, ValueError):
                nmi = np.nan


            # Keep NMI if valid, but do not drop SSE/n when NMI is invalid
            if np.isfinite(nmi) and 0.0 <= nmi <= 1.0:
                nmi_vec[i] = nmi
                self.client_last_seen_nmi[i] = nmi
            
            # Accumulate SSE/n and maintain per-client MSDC if values are valid
            if np.isfinite(sse_i) and n_i > 0:
                total_sse += sse_i
                total_n   += n_i

                msdc_i = sse_i / n_i
                prev = self.client_last_seen_msdc[i]
                if np.isfinite(prev):
                    self.client_delta_msdc[i] = prev - msdc_i
                else:
                    self.client_delta_msdc[i] = np.nan
                self.client_last_seen_msdc[i] = msdc_i
            
            #if cid is not invalid then add 1                            
            updated += 1

        # Average NMI over reported clients this round
        avg_nmi = float(np.nanmean(nmi_vec)) if np.isfinite(nmi_vec).any() else float("nan")
        avg_sse = (total_sse / total_n) if total_n > 0 else 0.0
        # record the last evaluated SSE
        self.last_avg_sse = float(avg_sse)
        
        if self.selection_mode == "adaptive":
            #the first round is for query purpose, so no record
            server_round = max(server_round-1,0) 
                                            
        # Build CSV row: [round, num_clients, avg_nmi, avg_sse]
        row = [int(server_round), int(updated), avg_nmi, avg_sse]

        row_client = [int(server_round), int(updated)] + [
            ("" if np.isnan(v) else float(v)) for v in nmi_vec
        ]
                
        # Append to CSV (helper should create file and write header if needed)
        if server_round > 0:
            append_row_csv(self.server_NMI_csv, self.server_NMI_header, row)
            append_row_csv(self.client_NMI_csv, self.client_NMI_header, row_client)

        # Also expose summary in Flower's progress metrics
        return avg_sse, {}
  
        #return 0.0, {}
    
    def evaluate(self, server_round, parameters):
        """
        Purpose: This method allows for server-side (centralized) evaluation of the global model 
        using a dataset available on the server, if one exists. It returns a single loss value 
        and optional metrics.
        Unlike configure_evaluate and aggregate_evaluate, this is not client-based but rather 
        a direct evaluation on the server, 
        useful when a centralized validation dataset is available.
        Typical Use: In supervised learning, this might involve testing the global model 
        on a server-side validation set to compute accuracy or loss.
        
        In this implementation,
        no centralized evaluation dataset is used, so the method returns the last average
        sum of squared errors (SSE) computed during `aggregate_fit`. This provides a
        consistent evaluation metric without requiring additional computation.

        Args:
            server_round (int): The current server round number.
            parameters (fl.common.Parameters): Current global parameters (centroids, unused).

        Returns:
            Tuple[float, Dict[str, Any]]: A tuple of (last_avg_sse, {}), where `last_avg_sse`
            is the average SSE from the most recent fit phase, and an empty metrics dictionary.
        """
        return self.last_avg_sse, {}

# -------------------------- Main --------------------------

def main():
    """
    Load config.yaml, prepare output dir, init strategy, and start Flower server.

    Only optional CLI:
      --config  Path to config.yaml (default: ../config/config.yaml)
    """
    
    # Define base directory (two levels up from script) and default paths
    BASE_DIR = Path(__file__).resolve().parents[1]
    DEFAULT_CFG = BASE_DIR / "config" / "config.yaml"
    DEFAULT_OUTPUT = BASE_DIR / "output"
    
    # Initialize argument parser for command-line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG), help="Path to config.yaml")
    args = ap.parse_args()
    
    # Load configuration from YAML file
    cfg = load_yaml(args.config)

    # ---- Server address & rounds ----
    server_addr = str(cfg.get("server", {}).get("address", "")).strip()
    if not server_addr:
        raise ValueError("Missing 'server.address' in config.yaml")
     
    # Extract simulation parameters 
    sim = cfg.get("sim", {}) or {}
    rounds = int(sim.get("rounds", 1))
    clients_number = sim.get("clients_number", 30)
    seed = int(sim.get("seed", 42))

    # ---- Model / sampling / selection ----
    # Extract model parameters
    model = cfg.get("model", {}) or {}
    k = int(model.get("k", sim.get("k", 10)))          # accept legacy sim.k
    dim = int(model.get("dim", sim.get("dim", 28 * 28)))
    
    # Extract sampling parameters
    sampling = cfg.get("sampling", {}) or {}
    fraction_fit = float(sampling.get("fraction_fit", 0.4))
    min_fit_clients = int(sampling.get("min_fit_clients",10))
    min_available_clients = int(sampling.get("min_available_clients", 20))
    
    # Extract sampling parameters
    selection = cfg.get("selection", {}) or {}
    selection_mode = str(selection.get("mode", "random")).lower()
    print(f"[Server] selection mode → {selection_mode}")
    
    if selection_mode == "adaptive":
        rounds += 1 # the first round is for query purpose 

    startup_wait_s = float(selection.get("startup_wait_s", 60.0))
    per_round_wait_s = float(selection.get("per_round_wait_s", 15.0))
    
    # keep three adaptive params if present
    adaptive_weight1 = float(selection.get("adaptive_weight1", 0.6))
    adaptive_weight2 = float(selection.get("adaptive_weight2", 0.4))
    adaptive_fairness = int(selection.get("adaptive_fairness", 0))
    adaptive_score_method = str(selection.get("adaptive_score_method", "sse")).lower()
    if selection_mode == "adaptive":
        print(f"[Server] adaptive score mode → {adaptive_score_method}")

    # ---- Logging/output ----
    logging_cfg = cfg.get("logging", {}) or {}
    runs_dir = Path(logging_cfg.get("runs_dir", str(DEFAULT_OUTPUT))).expanduser().resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(runs_dir)
    print(f"[Server] Logs → {run_dir}")

    # ---- Strategy ----
    strategy = FedKMeans(
        k=k,
        dim=dim,
        fraction_fit=fraction_fit,
        min_fit_clients=min_fit_clients,
        min_available_clients=min_available_clients,
        rounds=rounds,
        run_dir=run_dir,
        clients_number=clients_number,
        init_seed=seed,
        startup_wait_s=startup_wait_s,
        per_round_wait_s=per_round_wait_s,
        selection_mode=selection_mode,
        adaptive_weight1=adaptive_weight1,
        adaptive_weight2=adaptive_weight2,
        adaptive_fairness =adaptive_fairness,
        adaptive_score_method = adaptive_score_method,
        #A value like 0.9 means the EMA gives 90% weight to the previous average 
        # and 10% to the new value, controlling how quickly it adapts to changes.
        ema_decay=0.9,
    )
    
    # Start Flower server with error handling
    print("[Server] Starting Federated K-means...")
    fl.server.start_server(
        server_address=server_addr,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )

    save_path = os.path.join(strategy.run_dir, "final_model.npz")
    np.savez(save_path, centers=strategy.centroids)
    print(f"[Server] Saved final model to {save_path}")
    
    
    #Save centroid snapshots across all rounds 
    # [shape: (T, K, D), T = number of saved rounds, including initial round 0]
    all_save_path = os.path.join(strategy.run_dir, "all_models.npz")
    # If centroid_log is unexpectedly empty, save an empty array with shape (0, K, D)
    if len(strategy.centroid_log) == 0:
        all_centers = np.empty((0, strategy.k, strategy.dim), dtype=np.float32)
    else:
        # Stack centroid logs to create a 3D array of shape (T, K, D)
        all_centers = np.stack(strategy.centroid_log, axis=0).astype(np.float32)
    print(f"[Server] Centroid snapshots to save: {len(strategy.centroid_log)}")
    np.savez(all_save_path, centers=all_centers)
    print(f"[Server] Saved all models to {all_save_path}")

    print("[Server] Finished.")


if __name__ == "__main__":
    main()
