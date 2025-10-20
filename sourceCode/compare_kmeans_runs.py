#!/usr/bin/env python3
"""
Compare two federated K-means runs using ONLY the JSON summaries produced by plot_kmeans.py.

This script expects each run directory to contain:
    <RUN_DIR>/summary/run_summary.json

It loads both JSONs, prints a textual comparison, writes a single machine-readable
comparison JSON, and (optionally) plots bar charts comparing key aggregate metrics.

IMPORTANT:
- We do NOT read per-round CSV and do NOT plot per-round overlays/differences.
- Plots (when --plot is provided) are aggregate metric bar charts only.
- Rounds@X% follows plot_kmeans.py semantics:
    threshold = ratio * TARGET (TARGET=0.82), and the metric must stay above
    threshold for WINDOW=3 consecutive rounds. Metric y ∈ [0,1], higher-is-better.

Usage:
  python compare_kmeans_runs.py <RUN_DIR_A> <RUN_DIR_B> [--plot] [--labels "RunA" "RunB"]
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt


# =========================== JSON I/O ===========================

def load_run_summary_json(run_dir: Path) -> Optional[dict]:
    """
    Load the summary JSON emitted by plot_kmeans.py:
        <run_dir>/summary/run_summary.json
    Return a dict if found and valid; otherwise None.
    """
    p = run_dir / "summary" / "run_summary.json"
    if not p.exists():
        print(f"[ERR] Missing summary JSON: {p}")
        return None
    try:
        with p.open() as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERR] Failed to parse JSON: {p}  ({e})")
        return None


# =========================== Plot Helpers (aggregate bars) ===========================

def save_bar_pair(value_a, value_b, label_a, label_b, title, ylabel, out_path: Path):
    """
    Draw a simple two-bar comparison chart (A vs B).
    NaN or None values are handled by converting to 0 and annotating 'N/A'.
    """
    def norm(v):
        if v is None:
            return float("nan")
        try:
            return float(v)
        except Exception:
            return float("nan")

    va = norm(value_a)
    vb = norm(value_b)
    labels = [label_a, label_b]
    values = [0.0 if (math.isnan(va)) else va,
              0.0 if (math.isnan(vb)) else vb]

    plt.figure()
    bars = plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    # Annotate bars with exact values (or "N/A")
    for bar, v in zip(bars, [va, vb]):
        height = bar.get_height()
        txt = "N/A" if math.isnan(v) else f"{v:.3f}"
        plt.text(bar.get_x() + bar.get_width() / 2, height, txt,
                 ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] saved {out_path}")


# =========================== Main ===========================

def main():
    parser = argparse.ArgumentParser(description="Compare two federated K-means runs via JSON summaries only.")
    parser.add_argument("run_a", type=str, help="Path to run directory A")
    parser.add_argument("run_b", type=str, help="Path to run directory B")
    parser.add_argument("--labels", nargs=2, default=["RunA", "RunB"], help="Labels for A and B")
    parser.add_argument("--plot", action="store_true", help="If set, draw aggregate comparison bar charts")
    args = parser.parse_args()

    run_a = Path(args.run_a).expanduser().resolve()
    run_b = Path(args.run_b).expanduser().resolve()
    label_a, label_b = args.labels

    # Load JSON summaries (must exist)
    sum_a = load_run_summary_json(run_a)
    sum_b = load_run_summary_json(run_b)
    if sum_a is None or sum_b is None:
        print("\n[ABORT] Summary JSON missing. Please run plot_kmeans.py first to generate:")
        print("        <RUN_DIR>/summary/run_summary.json")
        return

    # Output folder for artifacts (JSON and optional charts)
    common_parent = run_a.parent if run_a.parent == run_b.parent else Path.cwd()
    ts = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    out_dir = common_parent / f"compare_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pull the fields we need (with safe defaults)
    def get(d, key, default=None):
        return d[key] if key in d else default

    # Shared semantics from plot_kmeans.py (read from A)
    ratio = float(get(sum_a, "nmi_ratio", 0.95))
    ratio_pct = int(round(ratio * 100))
    target = float(get(sum_a, "target_for_rounds_at_ratio", 0.82))
    window = int(get(sum_a, "stability_window", 3))

    # Build lean comparable dicts (only numbers we care about)
    A = {
        "label": label_a,
        "run_dir": get(sum_a, "run_dir", str(run_a)),
        "rounds_parsed": int(get(sum_a, "rounds_parsed", 0)),

        "final_sse": float(get(sum_a, "final_sse", float("nan"))),
        "best_sse": float(get(sum_a, "best_sse", float("nan"))),
        "sse_auc_sum": float(get(sum_a, "sse_auc_sum", float("nan"))),

        "final_nmi": float(get(sum_a, "final_nmi", float("nan"))),
        "best_nmi": float(get(sum_a, "best_nmi", float("nan"))),
        "nmi_auc_trapz": float(get(sum_a, "nmi_auc_trapz", float("nan"))),
        "rounds_at_ratio_target_based": get(sum_a, "rounds_at_ratio_target_based", None),

        "sample_return_ratio_mean": float(get(sum_a, "sample_return_ratio_mean", float("nan"))),
        "sample_return_ratio_std": float(get(sum_a, "sample_return_ratio_std", float("nan"))),

        "mean_sampled": float(get(sum_a, "mean_sampled", float("nan"))),
        "mean_returned": float(get(sum_a, "mean_returned", float("nan"))),
        "mean_dropout": float(get(sum_a, "mean_dropout", float("nan"))),

        "mean_client_rtime_s": float(get(sum_a, "mean_client_rtime_s", float("nan"))),
        "mean_round_time_s": float(get(sum_a, "mean_round_time_s", float("nan"))),
        "cumulative_energy_J": float(get(sum_a, "cumulative_energy_J", float("nan"))),
    }
    B = {
        "label": label_b,
        "run_dir": get(sum_b, "run_dir", str(run_b)),
        "rounds_parsed": int(get(sum_b, "rounds_parsed", 0)),

        "final_sse": float(get(sum_b, "final_sse", float("nan"))),
        "best_sse": float(get(sum_b, "best_sse", float("nan"))),
        "sse_auc_sum": float(get(sum_b, "sse_auc_sum", float("nan"))),

        "final_nmi": float(get(sum_b, "final_nmi", float("nan"))),
        "best_nmi": float(get(sum_b, "best_nmi", float("nan"))),
        "nmi_auc_trapz": float(get(sum_b, "nmi_auc_trapz", float("nan"))),
        "rounds_at_ratio_target_based": get(sum_b, "rounds_at_ratio_target_based", None),

        "sample_return_ratio_mean": float(get(sum_b, "sample_return_ratio_mean", float("nan"))),
        "sample_return_ratio_std": float(get(sum_b, "sample_return_ratio_std", float("nan"))),

        "mean_sampled": float(get(sum_b, "mean_sampled", float("nan"))),
        "mean_returned": float(get(sum_b, "mean_returned", float("nan"))),
        "mean_dropout": float(get(sum_b, "mean_dropout", float("nan"))),

        "mean_client_rtime_s": float(get(sum_b, "mean_client_rtime_s", float("nan"))),
        "mean_round_time_s": float(get(sum_b, "mean_round_time_s", float("nan"))),
        "cumulative_energy_J": float(get(sum_b, "cumulative_energy_J", float("nan"))),
    }

    # -------- Optional plots (aggregate bar charts) --------
    if args.plot:
        save_bar_pair(A["final_nmi"], B["final_nmi"], label_a, label_b,
                      "Final NMI", "NMI", out_dir / "final_nmi_bar.png")
        save_bar_pair(A["best_nmi"], B["best_nmi"], label_a, label_b,
                      "Best NMI", "NMI", out_dir / "best_nmi_bar.png")
        save_bar_pair(A["nmi_auc_trapz"], B["nmi_auc_trapz"], label_a, label_b,
                      "NMI AUC (trapz)", "AUC", out_dir / "nmi_auc_trapz_bar.png")
        save_bar_pair(A["rounds_at_ratio_target_based"], B["rounds_at_ratio_target_based"], label_a, label_b,
                      f"Rounds@{ratio_pct}% of target (stable {window})", "Round index",
                      out_dir / "rounds_at_ratio_target_bar.png")

        save_bar_pair(A["final_sse"], B["final_sse"], label_a, label_b,
                      "Final SSE", "SSE", out_dir / "final_sse_bar.png")
        save_bar_pair(A["best_sse"], B["best_sse"], label_a, label_b,
                      "Best SSE", "SSE", out_dir / "best_sse_bar.png")
        save_bar_pair(A["sse_auc_sum"], B["sse_auc_sum"], label_a, label_b,
                      "SSE AUC (sum)", "AUC", out_dir / "sse_auc_sum_bar.png")

        save_bar_pair(A["sample_return_ratio_mean"], B["sample_return_ratio_mean"], label_a, label_b,
                      "Sample Return Ratio (mean)", "ratio", out_dir / "part_ratio_mean_bar.png")
        save_bar_pair(A["sample_return_ratio_std"], B["sample_return_ratio_std"], label_a, label_b,
                      "Sample Return Ratio (std)", "std", out_dir / "part_ratio_std_bar.png")

        save_bar_pair(A["mean_client_rtime_s"], B["mean_client_rtime_s"], label_a, label_b,
                      "Mean Client Runtime", "seconds", out_dir / "mean_client_rtime_bar.png")
        save_bar_pair(A["mean_round_time_s"], B["mean_round_time_s"], label_a, label_b,
                      "Mean Round Time (server)", "seconds", out_dir / "mean_round_time_bar.png")
        save_bar_pair(A["cumulative_energy_J"], B["cumulative_energy_J"], label_a, label_b,
                      "Cumulative Energy", "J", out_dir / "cumulative_energy_bar.png")

    # -------- Build comparison table --------

    from math import isnan

    def _to_float(x):
        try:
            return float(x)
        except Exception:
            return float("nan")

    def _safe_pct_diff(b, a):
        """Return percentage change (B - A) / |A| * 100, handling zeros/NaNs."""
        b = _to_float(b); a = _to_float(a)
        if isnan(b) or isnan(a) or abs(a) < 1e-12:
            return float("nan")
        return (b - a) / abs(a) * 100.0

    def _winner(a, b, direction):
        """
        Decide winner given direction:
        - 'higher': greater is better
        - 'lower' : smaller is better
        - 'neutral': no winner (return 'neutral')
        Returns 'A' / 'B' / 'tie' / 'neutral' / 'unknown'

        Notes on 'neutral' vs 'tie':
        - 'tie'    means this metric HAS a direction (higher/lower is better),
                   and A == B (within tolerance), so neither side wins.
        - 'neutral' means this metric is DEFINITIONALLY non-comparative
                   (direction='neutral' in metric_specs). We never declare a
                   winner/loser for such metrics, even if values differ.
        """
        a = _to_float(a); b = _to_float(b)
        if isnan(a) and isnan(b):
            return "unknown"
        if direction == "neutral":
            return "neutral"
        if isnan(a):  # only B is valid
            return "B"
        if isnan(b):  # only A is valid
            return "A"
        if direction == "higher":
            if abs(a - b) < 1e-12:
                return "tie"
            return "B" if b > a else "A"
        if direction == "lower":
            if abs(a - b) < 1e-12:
                return "tie"
            return "B" if b < a else "A"
        return "unknown"

    metric_specs = {
        "final_nmi":                 {"direction": "higher", "label": "Final NMI"},
        "best_nmi":                  {"direction": "higher", "label": "Best NMI"},
        "nmi_auc_trapz":             {"direction": "higher", "label": "NMI AUC (trapz)"},
        "rounds_at_ratio_target_based": {"direction": "lower",  "label": f"Rounds@{ratio_pct}% of target (stable {window})"},

        "final_sse":                 {"direction": "lower",  "label": "Final SSE"},
        "best_sse":                  {"direction": "lower",  "label": "Best SSE"},
        "sse_auc_sum":               {"direction": "lower",  "label": "SSE AUC (sum)"},

        "sample_return_ratio_mean":  {"direction": "higher", "label": "Sample Return Ratio (mean)"},
        "sample_return_ratio_std":   {"direction": "lower",  "label": "Sample Return Ratio (std)"},

        "mean_client_rtime_s":       {"direction": "lower",  "label": "Mean Client Runtime (s)"},
        "mean_round_time_s":         {"direction": "lower",  "label": "Mean Round Time (s)"},
        "cumulative_energy_J":       {"direction": "lower",  "label": "Cumulative Energy (J)"},
    }

    comparisons = {}
    for k, spec in metric_specs.items():
        a_val = A.get(k, float("nan"))
        b_val = B.get(k, float("nan"))
        diff  = _to_float(b_val) - _to_float(a_val)
        pct   = _safe_pct_diff(b_val, a_val)
        win   = _winner(a_val, b_val, spec["direction"])
        comparisons[k] = {
            "label":     spec["label"],
            "direction": spec["direction"],
            "A":         _to_float(a_val),
            "B":         _to_float(b_val),
            "diff_B_minus_A": _to_float(diff),
            "pct_change_vs_A": _to_float(pct),
            "winner":    win,
        }

    scoreboard = {"A": 0, "B": 0, "tie": 0}
    for row in comparisons.values():
        if row["winner"] in scoreboard:
            scoreboard[row["winner"]] += 1

    comparison = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "run_a": str(run_a),
        "run_b": str(run_b),
        "label_a": label_a,
        "label_b": label_b,
        "nmi_ratio": ratio,
        "nmi_ratio_pct": ratio_pct,
        "target_for_rounds_at_ratio": target,
        "stability_window": window,
        "A": A,
        "B": B,
        "comparison": comparisons,
        "scoreboard": scoreboard,
    }

    # Save JSON
    json_path = out_dir / "comparison_summary.json"
    with json_path.open("w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison JSON saved   : {json_path}")

    # -------- Console summary --------
    print("\n===== COMPARISON SUMMARY =====")
    print(f"Run A [{comparison['label_a']}]: {comparison['A']['run_dir']}")
    print(f"Run B [{comparison['label_b']}]: {comparison['B']['run_dir']}")
    print(f"Results saved in      : {out_dir}")

    LABEL_W = 34
    def fmt(v, nd=3):
        from math import isnan
        if v is None or (isinstance(v, float) and isnan(v)):
            return "N/A"
        return f"{v:.{nd}f}"

    for key, spec in metric_specs.items():
        row = comparisons[key]
        label = spec["label"]
        a_val = row["A"]; b_val = row["B"]; diff = row["diff_B_minus_A"]
        winner = row["winner"]
        print(f"{label:<{LABEL_W}}: A={fmt(a_val)}  B={fmt(b_val)}  Δ={fmt(diff)}  → winner={winner}")

    print("\nScoreboard:", scoreboard)


if __name__ == "__main__":
    main()
