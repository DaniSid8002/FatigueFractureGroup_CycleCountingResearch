# Title: Fatigue Cycle Counting - Mean Crossing Method
# Version: 1
# Date: 2026-02-17
# Language: Python
# Platform: Library (use run(time, signal, ...) with caller-provided data)
#
# Description: This code performs fatigue cycle counting using the mean-crossing
# method: count how many times the signal crosses its mean level (upward and/or
# downward). Call run(time, signal, ...) to get crossing counts at the signal
# mean and optionally export to CSV or generate plots.
#
# Sources: ASTM E1049 level-crossing style; zero/mean crossing analysis.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. run(time, signal, ...) — main entry: compute mean, count crossings,
#    optionally export CSV and plot.
# 2. mean_crossing_cycle_counting(signal) — upward and downward crossings at mean.
# 3. plot_mean_crossing_cycles(...) / export_cycles(...) — optional output.

from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def mean_crossing_cycle_counting(signal: np.ndarray) -> List[dict]:
    """
    Mean crossing cycle counting: count upward and downward crossings at the
    signal mean. Returns two rows (upward, downward) with Range=0, Mean=signal
    mean, Count = number of crossings. StartIndex and EndIndex are -1.
    """
    signal = np.asarray(signal, dtype=float).ravel()
    if signal.size == 0:
        return []

    mean_level = float(np.mean(signal))
    up = (signal[:-1] < mean_level) & (signal[1:] >= mean_level)
    down = (signal[:-1] > mean_level) & (signal[1:] <= mean_level)
    n_up = float(np.sum(up))
    n_down = float(np.sum(down))

    # Nominal range for display (single level → zero width; use small band)
    rng = max(float(signal.max() - signal.min()) / 50.0, 1e-10) if signal.size > 1 else 0.0

    cycles = [
        {"Range": rng, "Mean": mean_level, "Count": n_up, "StartIndex": -1, "EndIndex": -1},
        {"Range": rng, "Mean": mean_level, "Count": n_down, "StartIndex": -1, "EndIndex": -1},
    ]
    return cycles


def plot_mean_crossing_cycles(
    time_data: np.ndarray,
    signal: np.ndarray,
    cycles: List[dict],
    output_path: str,
    bins: int = 20,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, linewidth=1, label="Signal")
    if len(cycles) > 0:
        mean_level = cycles[0]["Mean"]
        ax.axhline(mean_level, color="tab:red", linewidth=1, linestyle="--", label="Mean")
    ax.set_xlabel("Time")
    ax.set_ylabel("Signal")
    ax.set_title("Mean Crossing Cycle Counting - Signal and Mean Level")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    if len(cycles) >= 2 and (cycles[0]["Count"] > 0 or cycles[1]["Count"] > 0):
        labels = ["Upward", "Downward"]
        counts = [cycles[0]["Count"], cycles[1]["Count"]]
        x = [0, 1]
        bars = hist_ax.bar(x, counts, tick_label=labels, color=["tab:green", "tab:orange"], edgecolor="black")
        hist_ax.set_ylabel("Crossing count")
        hist_ax.set_title("Mean Crossing - Upward vs Downward Count")
    else:
        hist_ax.set_title("Mean Crossing (no crossings)")
        hist_ax.set_ylabel("Count")
    hist_fig.tight_layout()
    hist_fig.savefig(_add_suffix(output_path, "_hist"), dpi=150)
    plt.close(hist_fig)


def _add_suffix(path: str, suffix: str) -> str:
    if "." not in path:
        return f"{path}{suffix}"
    base, ext = path.rsplit(".", 1)
    return f"{base}{suffix}.{ext}"


def export_cycles(
    cycles: List[dict],
    output_csv: str,
    append_csv: Optional[str] = None,
    sort_by: Optional[str] = None,
) -> pd.DataFrame:
    df_cycles = pd.DataFrame(cycles, columns=["Range", "Mean", "Count", "StartIndex", "EndIndex"])
    if sort_by in {"Range", "Mean"}:
        df_cycles = df_cycles.sort_values(by=sort_by, ascending=True)
    df_cycles.to_csv(output_csv, index=False)
    if append_csv:
        header = not pd.io.common.file_exists(append_csv)
        df_cycles.to_csv(append_csv, mode="a", header=header, index=False)
    return df_cycles


def run(
    time: np.ndarray,
    signal: np.ndarray,
    do_plot: bool = False,
    output_csv: Optional[str] = None,
    append_csv: Optional[str] = None,
    plot_path: str = "mean_crossing_cycles.png",
    bins: int = 20,
    sort_by: Optional[str] = None,
) -> List[dict]:
    """
    Convenience wrapper to run the full mean crossing cycle counting workflow.

    PIPELINE
      1) Compute signal mean
      2) Count upward and downward crossings at the mean
      3) Optionally export to CSV and/or generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values.

      do_plot : bool
          If True, generates signal + mean line and crossing-count bar chart.

      output_csv : str or None
          If set, save counts to this CSV file (two rows: upward, downward).

      append_csv : str or None
          If set, append results to this CSV.

      plot_path : str
          Path for the main plot image (histogram gets _hist suffix).

      bins : int
          Unused; kept for API consistency.

      sort_by : str or None
          If "Range" or "Mean", sort rows before export.

    OUTPUT
      cycles : list of two dicts (upward, downward) with keys Range, Mean, Count,
          StartIndex, EndIndex. Count = number of crossings at the signal mean.
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")
    if signal.size == 0:
        raise ValueError("signal must be non-empty")

    cycles = mean_crossing_cycle_counting(signal)

    if output_csv:
        export_cycles(cycles, output_csv, append_csv=append_csv, sort_by=sort_by)

    if do_plot:
        plot_mean_crossing_cycles(time, signal, cycles, plot_path, bins=bins)

    return cycles
