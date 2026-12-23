# Title: Fatigue Cycle Counting - Racetrack Method
# Version: 2
# Date: 2026-03-14
# Language: Python
# Platform: Library (use run(time, signal, ...) with caller-provided data)
#
# Description: This code performs fatigue cycle counting using the Racetrack
# method on time-series load data. Call run(time, signal, ...) with time and
# signal arrays to extract turning points, count half and full cycles, and
# optionally export to CSV or generate plots, including a 3D range-mean histogram.
#
# Sources: This code is based on standard fatigue analysis techniques that
# come from ASTM sources and related literature.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. run(time, signal, ...) — main entry: extract turning points, count cycles,
#    optionally export CSV and plot.
# 2. turning_points_with_index(signal) — peaks and valleys.
# 3. racetrack_cycle_counting(tp_idx, tp_val) — stack-based Racetrack counting.
# 4. plot_racetrack_cycles(...) — signal plot, 2D histogram, optional 3D histogram.
# 5. export_cycles(...) — optional CSV export.

from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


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


def racetrack_cycle_counting(tp_idx, tp_val):
    """
    Racetrack cycle counting (ASTM E1049-style stack evaluation).
    Returns list of dicts with range, mean, count, start_idx, end_idx.
    """
    cycles = []
    stack_idx = []
    stack_val = []

    for idx, val in zip(tp_idx, tp_val):
        stack_idx.append(int(idx))
        stack_val.append(float(val))

        while len(stack_val) >= 3:
            range_prev = abs(stack_val[-2] - stack_val[-3])
            range_last = abs(stack_val[-1] - stack_val[-2])
            if range_last < range_prev:
                break

            mean = 0.5 * (stack_val[-2] + stack_val[-3])
            count = 0.5 if len(stack_val) == 3 else 1.0
            cycles.append(
                {
                    "Range": range_prev,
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


def _add_suffix(path, suffix):
    if "." not in path:
        return f"{path}{suffix}"
    base, ext = path.rsplit(".", 1)
    return f"{base}{suffix}.{ext}"


def plot_3d_range_mean_histogram(
    cycles,
    output_path,
    nbins_range_3d=10,
    nbins_mean_3d=10,
):
    """
    Plot a 3D histogram of cycle Range vs Mean, weighted by Count.
    """
    if not cycles:
        return

    ranges = np.array([c["Range"] for c in cycles], dtype=float)
    means = np.array([c["Mean"] for c in cycles], dtype=float)
    counts = np.array([c["Count"] for c in cycles], dtype=float)

    if ranges.size == 0:
        return

    # Handle degenerate cases where all values are the same
    if np.allclose(ranges.min(), ranges.max()):
        rmin = ranges.min() - 0.5
        rmax = ranges.max() + 0.5
    else:
        rmin, rmax = ranges.min(), ranges.max()

    if np.allclose(means.min(), means.max()):
        mmin = means.min() - 0.5
        mmax = means.max() + 0.5
    else:
        mmin, mmax = means.min(), means.max()

    range_edges = np.linspace(rmin, rmax, nbins_range_3d + 1)
    mean_edges = np.linspace(mmin, mmax, nbins_mean_3d + 1)

    hist, range_edges, mean_edges = np.histogram2d(
        ranges,
        means,
        bins=[range_edges, mean_edges],
        weights=counts,
    )

    xpos, ypos = np.meshgrid(range_edges[:-1], mean_edges[:-1], indexing="ij")
    xpos = xpos.ravel()
    ypos = ypos.ravel()
    zpos = np.zeros_like(xpos)

    dx = np.diff(range_edges)
    dy = np.diff(mean_edges)
    dx_grid, dy_grid = np.meshgrid(dx, dy, indexing="ij")
    dx_bar = dx_grid.ravel()
    dy_bar = dy_grid.ravel()
    dz = hist.ravel()

    mask = dz > 0
    xpos = xpos[mask]
    ypos = ypos[mask]
    zpos = zpos[mask]
    dx_bar = dx_bar[mask]
    dy_bar = dy_bar[mask]
    dz = dz[mask]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.bar3d(
        xpos,
        ypos,
        zpos,
        dx_bar,
        dy_bar,
        dz,
        shade=True,
        alpha=0.9,
    )

    ax.set_xlabel("Cycle Range")
    ax.set_ylabel("Cycle Mean")
    ax.set_zlabel("Weighted Count")
    ax.set_title("Racetrack 3D Range-Mean Histogram")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_racetrack_cycles(
    time_data,
    signal,
    tp_idx,
    tp_val,
    cycles,
    output_path,
    bins=20,
    plot_3d_hist=False,
    nbins_range_3d=10,
    nbins_mean_3d=10,
):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, linewidth=1, label="Signal")
    ax.scatter(time_data[tp_idx], tp_val, s=70, facecolors="none",
                    edgecolors="k", label="Turning Points")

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
    ax.set_title("Racetrack Cycle Counting - Turning Points and Cycles")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    ranges = [c["Range"] for c in cycles]
    hist_ax.hist(ranges, bins=bins, edgecolor="black")
    hist_ax.set_xlabel("Cycle Range")
    hist_ax.set_ylabel("Count")
    hist_ax.set_title("Racetrack Cycle Range Histogram")
    hist_fig.tight_layout()
    hist_fig.savefig(_add_suffix(output_path, "_hist"), dpi=150)
    plt.close(hist_fig)

    if plot_3d_hist:
        plot_3d_range_mean_histogram(
            cycles=cycles,
            output_path=_add_suffix(output_path, "_3d_hist"),
            nbins_range_3d=nbins_range_3d,
            nbins_mean_3d=nbins_mean_3d,
        )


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
    plot_path: str = "racetrack_cycles.png",
    bins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 10,
    nbins_mean_3d: int = 10,
    sort_by: Optional[str] = None,
) -> List[dict]:
    """
    Convenience wrapper to run the full Racetrack cycle counting workflow.

    PIPELINE
      1) Extract turning points from signal
      2) Perform Racetrack cycle counting
      3) Optionally export to CSV and/or generate plots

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
          If set, append cycles to this CSV (e.g. for multi-method comparison).

      plot_path : str
          Path for the main plot image.
          Additional outputs use suffixes:
            _hist     -> 2D range histogram
            _3d_hist  -> 3D range-mean histogram

      bins : int
          Number of bins for the 2D cycle range histogram.

      plot_3d_hist : bool
          If True, generate a 3D histogram of Range vs Mean weighted by Count.

      nbins_range_3d : int
          Number of bins along the range axis for the 3D histogram.

      nbins_mean_3d : int
          Number of bins along the mean axis for the 3D histogram.

      sort_by : str or None
          If "Range" or "Mean", sort cycles by that column before export.

    OUTPUT
      cycles : list of dicts with keys Range, Mean, Count, StartIndex, EndIndex
          Racetrack-counted cycles suitable for fatigue damage analysis.

    EXAMPLE
      time_data = df["Time"].to_numpy()
      signal = df["Signal"].to_numpy()
      cycles = run(
          time_data,
          signal,
          do_plot=True,
          plot_3d_hist=True,
          output_csv="racetrack_cycles.csv"
      )
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")
    if signal.size == 0:
        raise ValueError("signal must be non-empty")

    tp_idx, tp_val = turning_points_with_index(signal)
    cycles = racetrack_cycle_counting(tp_idx, tp_val)

    if output_csv:
        export_cycles(cycles, output_csv, append_csv=append_csv, sort_by=sort_by)

    if do_plot:
        plot_racetrack_cycles(
            time,
            signal,
            tp_idx,
            tp_val,
            cycles,
            plot_path,
            bins=bins,
            plot_3d_hist=plot_3d_hist,
            nbins_range_3d=nbins_range_3d,
            nbins_mean_3d=nbins_mean_3d,
        )

    return cycles