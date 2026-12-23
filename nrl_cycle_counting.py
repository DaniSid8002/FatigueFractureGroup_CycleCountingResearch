# Title: Fatigue Cycle Counting - NRL (National Luchtvaart Laboratorium) Method
# Version: 1
# Date: 2026-02-17
# Language: Python
# Platform: Library (use run(time, signal, ...) with caller-provided data)
#
# Description: This code performs fatigue cycle counting using the NRL method
# (National Luchtvaart Laboratorium / NLR, Netherlands). Call run(time, signal, ...)
# with time and signal arrays to extract turning points (reversals), apply
# stack-based range-pair counting consistent with ASTM E1049, and optionally
# export to CSV or generate plots.
#
# Sources: NRL/NLR cycle counting practice; ASTM E1049 and related literature.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. run(time, signal, ...) — main entry: extract reversals, NRL counting,
#    optionally export CSV and plot.
# 2. turning_points_with_index(signal) — peaks and valleys (reversals).
# 3. nrl_cycle_counting(tp_idx, tp_val) — stack-based range-pair (NRL style).
# 4. plot_nrl_cycles(...) / export_cycles(...) — optional output.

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


def nrl_cycle_counting(tp_idx, tp_val):
    """
    NRL (National Luchtvaart Laboratorium) cycle counting: stack-based
    range-pair extraction of full and half cycles from reversals (turning
    points). When the middle range is less than or equal to the adjacent
    range, a cycle is closed and removed from the stack.
    Returns list of dicts with Range, Mean, Count, StartIndex, EndIndex.
    """
    cycles = []
    stack_idx = []
    stack_val = []

    for idx, val in zip(tp_idx, tp_val):
        stack_idx.append(int(idx))
        stack_val.append(float(val))

        while len(stack_val) >= 3:
            middle_range = abs(stack_val[-2] - stack_val[-3])
            adjacent_range = abs(stack_val[-1] - stack_val[-2])
            if adjacent_range < middle_range:
                break

            rng = middle_range
            mean = 0.5 * (stack_val[-2] + stack_val[-3])
            count = 0.5 if len(stack_val) == 3 else 1.0
            cycles.append(
                {
                    "Range": rng,
                    "Mean": mean,
                    "Count": count,
                    "StartIndex": stack_idx[-3],
                    "EndIndex": stack_idx[-2],
                }
            )

            if len(stack_val) == 3:
                stack_val.pop(-3)
                stack_idx.pop(-3)
            else:
                stack_val.pop(-2)
                stack_idx.pop(-2)

    for i in range(len(stack_val) - 1):
        rng = abs(stack_val[i + 1] - stack_val[i])
        mean = 0.5 * (stack_val[i + 1] + stack_val[i])
        cycles.append(
            {
                "Range": rng,
                "Mean": mean,
                "Count": 0.5,
                "StartIndex": stack_idx[i],
                "EndIndex": stack_idx[i + 1],
            }
        )

    return cycles


def plot_nrl_cycles(time_data, signal, tp_idx, tp_val, cycles, output_path, bins=20):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, color="black", linewidth=1, label="Signal")
    ax.scatter(time_data[tp_idx], tp_val, color="tab:red", s=20, label="Reversals (TP)")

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
    ax.set_title("NRL (National Luchtvaart Laboratorium) Cycle Counting")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    ranges = [c["Range"] for c in cycles]
    hist_ax.hist(ranges, bins=bins, color="tab:gray", edgecolor="black")
    hist_ax.set_xlabel("Cycle Range")
    hist_ax.set_ylabel("Count")
    hist_ax.set_title("NRL Cycle Range Histogram")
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
    plot_path: str = "nrl_cycles.png",
    bins: int = 20,
    sort_by: Optional[str] = None,
) -> List[dict]:
    """
    Convenience wrapper to run the full NRL cycle counting workflow.

    PIPELINE
      1) Extract reversals (turning points) from signal
      2) Perform NRL stack-based range-pair cycle counting
      3) Optionally export to CSV and/or generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values (stress, strain, load, etc.).

      do_plot : bool
          If True, generates signal + reversals plot and range histogram.

      output_csv : str or None
          If set, save cycles to this CSV file.

      append_csv : str or None
          If set, append cycles to this CSV.

      plot_path : str
          Path for the main plot image (histogram gets _hist suffix).

      bins : int
          Number of bins for the cycle range histogram.

      sort_by : str or None
          If "Range" or "Mean", sort cycles by that column before export.

    OUTPUT
      cycles : list of dicts with keys Range, Mean, Count, StartIndex, EndIndex
          NRL-counted cycles for fatigue analysis.

    EXAMPLE
      time_data = df["Time"].to_numpy()
      signal = df["Signal"].to_numpy()
      cycles = run(time_data, signal, do_plot=True, output_csv="nrl_cycles.csv")
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")
    if signal.size == 0:
        raise ValueError("signal must be non-empty")

    tp_idx, tp_val = turning_points_with_index(signal)
    cycles = nrl_cycle_counting(tp_idx, tp_val)

    if output_csv:
        export_cycles(cycles, output_csv, append_csv=append_csv, sort_by=sort_by)

    if do_plot:
        plot_nrl_cycles(time, signal, tp_idx, tp_val, cycles, plot_path, bins=bins)

    return cycles
