#!/usr/bin/env python3
# Plot K-means CSVs produced by server_kmeans.py (single-run).
#
# Command line interface (simplified):
#   - --run_dir is REQUIRED. It points to one specific run directory (e.g., kmeans-YYYYMMDD-HHMMSS).
#   - --plot is OPTIONAL. If provided, the script generates plots inside <run_dir>/plots/.
#     If omitted, only textual summary statistics are printed.
#   - Convergence detection (--conv_tol, --conv_window, --nmi_tol, --nmi_window) and NMI ratio
#     are OPTIONAL, but now have DEFAULT values. That means convergence detection is always performed,
#     even when the user does not specify any threshold or window.
#
# Example usage:
#   python plot_kmeans.py --run_dir /home/ubuntu/output/kmeans-20250911-101500
#   python plot_kmeans.py --run_dir ./runs/kmeans-20250911-220000 --plot
#
# CSV schema (modern format only, no legacy fallbacks):
#   round, num_sampled, num_returned, avg_sse, avg_nmi, avg_client_rtime, round_time_s, sum_energy_j
#
# Analysis provided:
#   - Time-series metrics per round (SSE, NMI, time, energy, participation ratio).
#   - Convergence detection for SSE and NMI based on tolerance + sliding window.
#   - NMI quality metrics: AUC (area under curve) and Rounds@X% (default: 95%).
#   - Stability summary of sample return ratio across rounds ('high-stable' vs 'variable').
#   - Optional plots showing trends over training rounds.

import argparse
import csv
import statistics
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt

import json
from datetime import datetime


def load_server(csv_path: Path):
    """Load server-side metrics from the run CSV file.

    This function enforces that the CSV has the modern schema only.
    Each row is parsed and converted into a dictionary with typed fields.

    Args:
        csv_path: Path to 'server_fit_round.csv' inside a run directory.

    Returns:
        rows (list of dicts): Each dict contains keys:
            'round', 'num_sampled', 'num_returned',
            'avg_sse', 'avg_nmi', 'avg_client_rtime', 'round_time_s', 'sum_energy_j'.
        Returns an empty list if file is missing or schema mismatches.
    """
    rows = []
    if not csv_path.exists():
        print(f"[ERR] missing {csv_path}")
        return rows

    with csv_path.open() as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        required = [
            "round", "num_sampled", "num_returned",
            "avg_sse", "avg_nmi", "avg_client_rtime", "round_time_s", "sum_energy_j"
        ]
        if not all(c in cols for c in required):
            print(f"[ERR] CSV schema mismatch. Required columns: {required}\nGot: {cols}")
            return rows

        for row in reader:
            rows.append({
                "round": int(row["round"]),
                "num_sampled": int(row["num_sampled"]),
                "num_returned": int(row["num_returned"]),
                "avg_sse": float(row["avg_sse"]),
                "avg_nmi": float(row["avg_nmi"]),
                "avg_client_rtime": float(row["avg_client_rtime"]),
                "round_time_s": float(row["round_time_s"]),
                "sum_energy_j": float(row["sum_energy_j"]),
            })
    return rows


def save_line(x, y, title, ylabel, out: Path, vline_round: Optional[int] = None):
    """Plot a single line (with round markers) and save to disk.

    Args:
        x: List of round indices (x-axis).
        y: Corresponding metric values (y-axis).
        title: Title of the figure.
        ylabel: Label for y-axis.
        out: Output image path (e.g., PNG file).
        vline_round: Optional round index at which to draw a vertical dashed line
                     (commonly used to indicate convergence).
    """
    if not x:
        print(f"[WARN] no data for {title}")
        return
    plt.figure()
    plt.plot(x, y, marker="o")
    if vline_round is not None:
        plt.axvline(vline_round, linestyle="--", alpha=0.6)
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"[OK] saved {out}")


def save_line_dual(x, y1, y2, label1, label2, title, ylabel, out: Path, vline_round: Optional[int] = None):
    """Plot two series on the same axes (shared y-axis) and save.

    Useful for comparing related counts such as sampled vs returned clients.
    """
    if not x:
        print(f"[WARN] no data for {title}")
        return
    plt.figure()
    plt.plot(x, y1, marker="o", label=label1)
    plt.plot(x, y2, marker="s", label=label2)
    if vline_round is not None:
        plt.axvline(vline_round, linestyle="--", alpha=0.6)
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"[OK] saved {out}")


def save_line_dual_yaxes(
    x, y_left, y_right,
    label_left, label_right,
    title, ylab_left, ylab_right,
    out: Path, vline_round: Optional[int] = None,
):
    """Plot two series with two y-axes (left/right scales) and save.

    Args:
        x: Rounds on x-axis.
        y_left: Series to be plotted against the left y-axis.
        y_right: Series to be plotted against the right y-axis.
        label_left: Legend label for left series.
        label_right: Legend label for right series.
        title: Title of the figure.
        ylab_left: Label for left y-axis.
        ylab_right: Label for right y-axis.
        out: Output file path.
        vline_round: Optional vertical line to mark convergence.
    """
    if not x:
        print(f"[WARN] no data for {title}")
        return
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    ax1.plot(x, y_left, marker="o", label=label_left)
    ax2.plot(x, y_right, marker="s", label=label_right)
    if vline_round is not None:
        ax1.axvline(vline_round, linestyle="--", alpha=0.6)
    ax1.set_title(title)
    ax1.set_xlabel("Round")
    ax1.set_ylabel(ylab_left)
    ax2.set_ylabel(ylab_right)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Build a combined legend (collect lines from both axes).
    lines = ax1.get_lines() + ax2.get_lines()
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="best")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] saved {out}")


def summarize_participation_ratio(participation_ratios: List[float]):
    """Summarize the stability of sample return ratios across rounds.

    Heuristic rule:
      - 'high-stable': mean return ratio >= 0.90 AND stdev <= 0.05
      - 'variable'   : otherwise

    Notes:
        - participation_ratios is a list of (num_returned / num_sampled) per round.
        - This reflects how reliably sampled clients return results,
          not how many clients were sampled out of the total population.

    Returns:
        tuple(label: str, mean_ratio: float, std_ratio: float)
          label       → 'high-stable', 'variable', or 'unknown'
          mean_ratio  → mean of participation_ratios
          std_ratio   → standard deviation of participation_ratios
    """
    if not participation_ratios:
        return "unknown", 0.0, 0.0

    mean_r = float(sum(participation_ratios) / len(participation_ratios))
    try:
        std_r = float(statistics.pstdev(participation_ratios))
    except Exception:
        std_r = 0.0

    label = "high-stable" if (mean_r >= 0.90 and std_r <= 0.05) else "variable"
    return label, mean_r, std_r


def detect_convergence(rounds, series, tol: float, window: int) -> Optional[int]:
    """Detect convergence in a metric series using tolerance + sliding window.

    Definition:
      The first round r such that for the next (window-1) steps,
      all absolute differences |Δseries| <= tol.

    Returns:
      The round index where stability begins, or None if never stabilized.
    """
    if not rounds or not series or len(series) < window:
        return None
    for i in range(len(series) - window + 1):
        seg = series[i : i + window]
        deltas = [abs(seg[j] - seg[j - 1]) for j in range(1, len(seg))]
        if all(d <= tol for d in deltas):
            return rounds[i]
    return None


def auc_trapz(x, y) -> float:
    """Compute area under the curve (AUC) using trapezoidal rule.

    Returns NaN if x and y lengths mismatch or data is missing.
    """
    if not x or len(x) != len(y):
        return float("nan")
    return float(np.trapz(y, x))


def rounds_at_ratio(x_rounds, y_series, ratio: float) -> Optional[int]:
    """Return the earliest round where a normalized metric stably reaches
    `ratio * target`, using a short stability window.

    IMPORTANT:
      - This function is intended for normalized metrics y ∈ [0, 1], e.g., NMI/accuracy.
      - It is NOT suitable for "lower-is-better" metrics (e.g., SSE/loss).

    Rule:
      - Let target = 0.85 (85%).
      - Let threshold = ratio * target (default usage passes ratio=0.95 → 0.8075).
      - Find the earliest round r such that y(r..r+window-1) are all ≥ threshold,
        where window = 5 (to avoid counting a single noisy spike).

    Args:
        x_rounds: Monotonically increasing round indices (e.g., [1, 2, 3, ...]).
        y_series: Normalized metric values in [0, 1], aligned with `x_rounds`.
        ratio:    Fraction applied to the fixed `target` (e.g., 0.95).

    Returns:
        The earliest round index from `x_rounds` that satisfies the stability
        requirement, or None if no such window exists.
    """
    if not x_rounds or not y_series or len(x_rounds) != len(y_series):
        return None

    # Fixed defaults per spec:
    TARGET = 0.85  # absolute goal level (85%)
    WINDOW = 5     # consecutive rounds required for stability

    threshold = ratio * TARGET
    n = len(y_series)
    if n < WINDOW:
        return None

    # Sliding window: require WINDOW consecutive points >= threshold.
    for i in range(0, n - WINDOW + 1):
        ok = True
        for j in range(WINDOW):
            if y_series[i + j] < threshold:
                ok = False
                break
        if ok:
            return x_rounds[i]

    return None


def main():
    """Main routine: parse args, load run data, optionally plot, and print summary."""
    ap = argparse.ArgumentParser()

    # Required run directory (one run only, no auto-search).
    ap.add_argument("--run_dir", required=True,
        help="Path to a specific run directory (kmeans-YYYYMMDD-HHMMSS)")

    # Optional flag to enable plotting (default is summary only).
    ap.add_argument("--plot", action="store_true",
        help="If set, generate plots under <run_dir>/plots/")

    # Convergence detection parameters (with defaults so detection always runs).
    ap.add_argument("--conv_tol", type=float, default=1e-3,
        help="Tolerance for SSE convergence (abs delta). Default: 1e-3")
    ap.add_argument("--conv_window", type=int, default=5,
        help="Window length for SSE convergence detection. Default: 5")
    ap.add_argument("--nmi_tol", type=float, default=5e-3,
        help="Tolerance for NMI convergence (abs delta). Default: 5e-3")
    ap.add_argument("--nmi_window", type=int, default=5,
        help="Window length for NMI convergence detection. Default: 5")

    # NMI quality threshold (Rounds@X%).
    ap.add_argument("--nmi_ratio", type=float, default=0.95,
        help="Rounds@X% for NMI (default: 0.95 means Rounds@95%)")

    args = ap.parse_args()

    # Check run directory.
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"[ERR] run directory not found: {run_dir}")
        return

    # Load CSV data (FIT-phase CSV with avg_client_rtime included).
    server_csv = run_dir / "server_fit_round.csv"
    rows = load_server(server_csv)
    if not rows:
        print("[ERR] no rows parsed from CSV")
        return

    # Extract metric series.
    rounds = [r["round"] for r in rows]
    num_sampled = [r["num_sampled"] for r in rows]
    num_returned = [r["num_returned"] for r in rows]
    avg_sse = [r["avg_sse"] for r in rows]
    avg_nmi = [r["avg_nmi"] for r in rows]
    avg_client_rtime = [r["avg_client_rtime"] for r in rows]  # NEW
    round_time = [r["round_time_s"] for r in rows]
    energy = [r["sum_energy_j"] for r in rows]

    # Derived metrics.
    # part_ratio: per-round sample return ratio
    part_ratio = [(ret / samp) if samp > 0 else 0.0
                  for ret, samp in zip(num_returned, num_sampled)]

    # cum_energy: cumulative (prefix-sum) energy across rounds,
    # useful for energy budgeting and trend plot
    cum_energy = []
    acc = 0.0
    for e in energy:
        acc += e
        cum_energy.append(acc)

    # Convergence detection.
    # Convergence is a local-stability event under (tol, window). It may occur
    # early on noisy series and does not imply the metric will not improve later.
    conv_round_sse = detect_convergence(rounds, avg_sse,
                                        tol=args.conv_tol,
                                        window=max(2, args.conv_window))
    conv_round_nmi = detect_convergence(rounds, avg_nmi,
                                        tol=args.nmi_tol,
                                        window=max(2, args.nmi_window))

    # NMI metrics.
    nmi_auc = auc_trapz(rounds, avg_nmi)
    rounds_at_x = rounds_at_ratio(rounds, avg_nmi, args.nmi_ratio)

    # === Plotting (optional) ===
    if args.plot:
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        save_line(rounds, avg_nmi, "Average NMI per Round", "Avg NMI",
                  plots_dir / "avg_nmi.png", vline_round=conv_round_nmi)
        save_line(rounds, avg_sse, "Average SSE per Round", "Avg SSE",
                  plots_dir / "avg_sse.png", vline_round=conv_round_sse)
        save_line_dual(rounds, num_sampled, num_returned, "sampled", "returned",
                       "Clients per Round", "#Clients",
                       plots_dir / "clients_sampled_returned.png",
                       vline_round=conv_round_nmi or conv_round_sse)
        save_line(rounds, part_ratio, "Participation Ratio per Round",
                  "returned / sampled",
                  plots_dir / "participation_ratio.png",
                  vline_round=conv_round_nmi or conv_round_sse)
        save_line(rounds, avg_client_rtime, "Average Client Runtime per Round", "Seconds",
                  plots_dir / "avg_client_rtime.png",
                  vline_round=conv_round_nmi or conv_round_sse)
        save_line(rounds, round_time, "Round Time (Server Wall Clock)", "Seconds",
                  plots_dir / "round_time.png",
                  vline_round=conv_round_nmi or conv_round_sse)
        save_line(rounds, energy, "Energy per Round (sum over clients)", "J",
                  plots_dir / "energy_per_round.png",
                  vline_round=conv_round_nmi or conv_round_sse)
        save_line(rounds, cum_energy, "Cumulative Energy", "J",
                  plots_dir / "energy_cumulative.png",
                  vline_round=conv_round_nmi or conv_round_sse)
        save_line_dual_yaxes(rounds, avg_sse, avg_nmi,
                             label_left="Avg SSE", label_right="Avg NMI",
                             title="SSE & NMI vs Round",
                             ylab_left="Avg SSE", ylab_right="Avg NMI",
                             out=plots_dir / "sse_nmi_dual_axes.png",
                             vline_round=conv_round_nmi or conv_round_sse)

    # === Textual summary (always printed) ===
    mode_label, mean_ratio, std_ratio = summarize_participation_ratio(part_ratio)
    final_sse = avg_sse[-1] if avg_sse else float("nan")
    final_nmi = avg_nmi[-1] if avg_nmi else float("nan")
    total_energy = cum_energy[-1] if cum_energy else 0.0
    mean_round_time = float(sum(round_time) / len(round_time)) if round_time else 0.0
    mean_client_rtime = float(sum(avg_client_rtime) / len(avg_client_rtime)) if avg_client_rtime else 0.0  # NEW

    print("\n===== RUN SUMMARY =====")
    # --- Pretty printing with aligned labels---
    LABEL_W = 24  # left column width; tweak if needed

    print(f"{'Run dir':<{LABEL_W}}: {run_dir}")
    print(f"{'Rounds (parsed)':<{LABEL_W}}: {len(rounds)}")
    print(f"{'Participation ratio':<{LABEL_W}}: mean={mean_ratio:.3f}, std={std_ratio:.3f}  -> {mode_label}")
    print(f"{'Final avg_sse':<{LABEL_W}}: {final_sse:.6f}")
    print(f"{'Final avg_nmi':<{LABEL_W}}: {final_nmi:.6f}")
    print(f"{'NMI AUC (trapz)':<{LABEL_W}}: {nmi_auc:.6f}")

    # Keep label fixed so alignment never breaks; put the % into the VALUE column
    print(
        f"{'Rounds@X% (NMI)':<{LABEL_W}}: "
        f"{int(args.nmi_ratio*100)}% -> {rounds_at_x if rounds_at_x is not None else 'N/A'}"
    )

    print(
        f"{'SSE convergence round':<{LABEL_W}}: "
        f"{conv_round_sse if conv_round_sse is not None else 'N/A'} "
        f"(tol={args.conv_tol}, window={args.conv_window})"
    )
    print(
        f"{'NMI convergence round':<{LABEL_W}}: "
        f"{conv_round_nmi if conv_round_nmi is not None else 'N/A'} "
        f"(tol={args.nmi_tol}, window={args.nmi_window})"
    )
    print(f"{'Cumulative energy':<{LABEL_W}}: {total_energy:.3f} J")
    print(f"{'Mean client runtime':<{LABEL_W}}: {mean_client_rtime:.3f} s")  # NEW
    print(f"{'Mean round time':<{LABEL_W}}: {mean_round_time:.3f} s")

    if args.plot:
        print(f"{'Plots saved in':<{LABEL_W}}: {run_dir / 'plots'}")

    # --- Write a machine-readable summary for downstream comparison tools ---
    # Extra metrics that are useful for comparisons:
    best_sse = min(avg_sse) if avg_sse else float("nan")
    best_nmi = max(avg_nmi) if avg_nmi else float("nan")
    sse_auc_sum = float(sum(avg_sse)) if avg_sse else float("nan")  # discrete SUM AUC for SSE (lower is better)

    summary_dir = run_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "run_dir": str(run_dir),
        "rounds_parsed": len(rounds),

        # Core metrics
        "final_sse": final_sse,
        "best_sse": best_sse,
        "sse_auc_sum": sse_auc_sum,       # lower is better
        "final_nmi": final_nmi,
        "best_nmi": best_nmi,
        "nmi_auc_trapz": nmi_auc,         # higher is better

        # Rounds@X% using this script's current semantics:
        # threshold = args.nmi_ratio * TARGET, TARGET=0.82, WINDOW=3 consecutive rounds.
        "nmi_ratio": args.nmi_ratio,
        "rounds_at_ratio_target_based": rounds_at_x,
        "target_for_rounds_at_ratio": 0.82,
        "stability_window": 3,

        # Participation stability (returned/sampled)
        "sample_return_ratio_mean": mean_ratio,
        "sample_return_ratio_std": std_ratio,
        "sample_return_ratio_label": mode_label,

        # Client counts
        "mean_sampled": float(sum(num_sampled))/len(num_sampled) if num_sampled else float("nan"),
        "mean_returned": float(sum(num_returned))/len(num_returned) if num_returned else float("nan"),
        "mean_dropout": (
            (float(sum(num_sampled))/len(num_sampled)) - (float(sum(num_returned))/len(num_returned))
        ) if (num_sampled and num_returned) else float("nan"),

        # Time & energy
        "mean_client_rtime_s": mean_client_rtime,   # NEW
        "mean_round_time_s": mean_round_time,
        "cumulative_energy_J": total_energy,

        # Convergence info
        "sse_convergence_round": conv_round_sse,
        "sse_conv_tol": args.conv_tol,
        "sse_conv_window": args.conv_window,
        "nmi_convergence_round": conv_round_nmi,
        "nmi_conv_tol": args.nmi_tol,
        "nmi_conv_window": args.nmi_window,
    }

    # Save JSON
    json_path = summary_dir / "run_summary.json"
    with json_path.open("w") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Run summary JSON saved  : {json_path}")


if __name__ == "__main__":
    main()
