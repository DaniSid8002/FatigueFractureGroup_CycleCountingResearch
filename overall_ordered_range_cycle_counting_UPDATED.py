# Title: Fatigue Cycle Counting - Overall Ordered Range Method
# Version: 1
# Date: 2026-02-17
# Language: Python
# Platform: Library (use run(time, signal, ...) with caller-provided data)
#
# Description: This code performs fatigue cycle counting using the overall
# ordered range method (ASTM E1049 style). Call run(time, signal, ...) with
# time and signal arrays to extract turning points, form half cycles from
# consecutive turning-point ranges, order them by range magnitude (largest
# first by default), and optionally export to CSV or generate plots.
#
# Sources: This code is based on standard fatigue analysis techniques that
# come from ASTM sources and related literature.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. run(time, signal, ...) — main entry: extract turning points, count and
#    order cycles, optionally export CSV and plot.
# 2. turning_points_with_index(signal) — peaks and valleys.
# 3. overall_ordered_range_cycle_counting(tp_idx, tp_val, ...) — half cycles
#    ordered by range.
# 4. plot_overall_ordered_range_cycles(...) / export_cycles(...) — optional output.

from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def turning_points_with_index(signal):
    if signal.size == 0:
        return np.array([], dtype=int), np.array([])

    filtered_idx = []
    filtered_val = []
    last_val = None
    for i, v in enumerate(signal):
        if last_val is None or v != last_val:
            filtered_idx.append(i)
            filtered_val.append(v)
            last_val = v

    if len(filtered_val) == 1:
        idx = np.array(filtered_idx, dtype=int)
        val = np.array(filtered_val, dtype=float)
        return idx, val

    tp_idx = [filtered_idx[0]]
    tp_val = [filtered_val[0]]
    for i in range(1, len(filtered_val) - 1):
        prev_v = filtered_val[i - 1]
        curr_v = filtered_val[i]
        next_v = filtered_val[i + 1]
        if (curr_v > prev_v and curr_v > next_v) or (curr_v < prev_v and curr_v < next_v):
            tp_idx.append(filtered_idx[i])
            tp_val.append(curr_v)

    tp_idx.append(filtered_idx[-1])
    tp_val.append(filtered_val[-1])
    return np.array(tp_idx, dtype=int), np.array(tp_val, dtype=float)


def overall_ordered_range_cycle_counting(
    tp_idx,
    tp_val,
    order: str = "descending",
) -> List[dict]:
    """
    Overall ordered range cycle counting: each consecutive pair of turning
    points forms one half cycle; the list is then ordered by range magnitude.
    order: "descending" (largest range first) or "ascending" (smallest first).
    Returns list of dicts with Range, Mean, Count, StartIndex, EndIndex.
    """
    cycles = []
    n = len(tp_val)
    for i in range(n - 1):
        rng = abs(tp_val[i + 1] - tp_val[i])
        mean = 0.5 * (tp_val[i + 1] + tp_val[i])
        cycles.append(
            {
                "Range": rng,
                "Mean": mean,
                "Count": 0.5,
                "StartIndex": int(tp_idx[i]),
                "EndIndex": int(tp_idx[i + 1]),
            }
        )
    if order == "descending":
        cycles.sort(key=lambda c: c["Range"], reverse=True)
    elif order == "ascending":
        cycles.sort(key=lambda c: c["Range"], reverse=False)
    else:
        raise ValueError('order must be "ascending" or "descending", got %r' % order)
    return cycles


def plot_overall_ordered_range_cycles(time_data, signal, tp_idx, tp_val, cycles, output_path, bins=20):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, color="tab:blue", linewidth=1, label="Signal")
    ax.scatter(time_data[tp_idx], tp_val, color="tab:red", s=20, label="Turning Points")

    for cycle in cycles:
        start_i = cycle["StartIndex"]
        end_i = cycle["EndIndex"]
        if start_i < 0 or end_i >= len(time_data):
            continue
        mid_t = 0.5 * (time_data[start_i] + time_data[end_i])
        ax.vlines(
            mid_t,
            cycle["Mean"] - 0.5 * cycle["Range"],
            cycle["Mean"] + 0.5 * cycle["Range"],
            color="tab:blue",
            alpha=0.2,
            linewidth=1,
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Signal")
    ax.set_title("Overall Ordered Range Cycle Counting - Turning Points and Cycles")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    ranges = [c["Range"] for c in cycles]
    hist_ax.hist(ranges, bins=bins, color="tab:blue", edgecolor="black")
    hist_ax.set_xlabel("Cycle Range")
    hist_ax.set_ylabel("Count")
    hist_ax.set_title("Overall Ordered Range - Cycle Range Histogram")
    hist_fig.tight_layout()
    hist_fig.savefig(_add_suffix(output_path, "_hist"), dpi=150)
    plt.close(hist_fig)


def _add_suffix(path, suffix):
    if "." not in path:
        return f"{path}{suffix}"
    base, ext = path.rsplit(".", 1)
    return f"{base}{suffix}.{ext}"


def export_cycles(cycles, output_csv, append_csv=None, sort_by=None):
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
    plot_path: str = "overall_ordered_range_cycles.png",
    bins: int = 20,
    sort_by: Optional[str] = None,
    order: str = "descending",
) -> List[dict]:
    """
    Convenience wrapper to run the full overall ordered range cycle counting workflow.

    PIPELINE
      1) Extract turning points from signal
      2) Form half cycles from consecutive turning-point pairs
      3) Order cycles by range magnitude (descending or ascending)
      4) Optionally export to CSV and/or generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values (stress, strain, load, etc.).

      do_plot : bool
          If True, generates signal + turning points plot and range histogram.

      output_csv : str or None
          If set, save cycles to this CSV file.

      append_csv : str or None
          If set, append cycles to this CSV.

      plot_path : str
          Path for the main plot image (histogram gets _hist suffix).

      bins : int
          Number of bins for the cycle range histogram.

      sort_by : str or None
          If "Range" or "Mean", sort cycles again by that column before export
          (overrides order for CSV only if set).

      order : str
          Order of half cycles by range magnitude. Use "descending" for
          largest range first (typical for damage summation), or "ascending"
          for smallest first. User can choose either ordering.

    OUTPUT
      cycles : list of dicts with keys Range, Mean, Count, StartIndex, EndIndex
          Half cycles (Count=0.5 each) ordered by range.

    EXAMPLE
      time_data = df["Time"].to_numpy()
      signal = df["Signal"].to_numpy()
      # Largest range first (default):
      cycles = run(time_data, signal, do_plot=True, order="descending")
      # Smallest range first:
      cycles = run(time_data, signal, order="ascending", output_csv="ordered_asc.csv")
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")
    if signal.size == 0:
        raise ValueError("signal must be non-empty")
    if order not in ("ascending", "descending"):
        raise ValueError('order must be "ascending" or "descending", got %r' % order)

    tp_idx, tp_val = turning_points_with_index(signal)
    cycles = overall_ordered_range_cycle_counting(tp_idx, tp_val, order=order)

    if output_csv:
        export_cycles(cycles, output_csv, append_csv=append_csv, sort_by=sort_by)

    if do_plot:
        plot_overall_ordered_range_cycles(time, signal, tp_idx, tp_val, cycles, plot_path, bins=bins)

    return cycles
