# Title: Fatigue Cycle Counting - Level-Crossing Method
# Version: 1
# Date: 2026-02-17
# Language: Python
# Platform: Library (use run(time, signal, ...) with caller-provided data)
#
# Description: This code performs fatigue cycle counting using the level-crossing
# method (ASTM E1049). Call run(time, signal, ...) with time and signal arrays
# to count upward crossings at each level, output counts per level band (range,
# mean, count), and optionally export to CSV or generate plots.
#
# Sources: This code is based on standard fatigue analysis techniques that
# come from ASTM sources and related literature.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. run(time, signal, ...) — main entry: define levels, count crossings,
#    optionally export CSV and plot.
# 2. level_crossing_cycle_counting(signal, levels) — upward crossings per level.
# 3. plot_level_crossing_cycles(...) / export_cycles(...) — optional output.

from typing import List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def level_crossing_cycle_counting(
    signal: np.ndarray,
    levels: Optional[np.ndarray] = None,
    n_levels: int = 20,
    lower_reference: Optional[float] = None,
    upper_reference: Optional[float] = None,
) -> List[dict]:
    """
    Level-crossing cycle counting (ASTM E1049): count upward crossings at each
    level. Levels define bands between lower and upper reference stress/strain
    levels; each band yields one row: Range (band width), Mean (band center),
    Count (number of upward crossings at the lower edge).
    StartIndex and EndIndex are -1 (aggregate count per level).

    Level definition (first applicable):
      - If levels is provided, it is used as the level boundaries.
      - Else if both lower_reference and upper_reference are provided, levels
        are linspace(lower_reference, upper_reference, n_levels + 1).
      - Else levels = linspace(signal.min(), signal.max(), n_levels + 1).
    """
    signal = np.asarray(signal, dtype=float).ravel()
    if signal.size == 0:
        return []

    if levels is not None:
        levels = np.asarray(levels, dtype=float).ravel()
        n_levels = len(levels) - 1
    elif lower_reference is not None and upper_reference is not None:
        levels = np.linspace(float(lower_reference), float(upper_reference), n_levels + 1)
    else:
        levels = np.linspace(signal.min(), signal.max(), n_levels + 1)

    cycles = []
    for i in range(n_levels):
        L = levels[i]
        # Upward crossing: signal was below L and is now >= L
        cross = (signal[:-1] < L) & (signal[1:] >= L)
        count = float(np.sum(cross))
        rng = abs(levels[i + 1] - levels[i])
        mean = 0.5 * (levels[i] + levels[i + 1])
        cycles.append(
            {
                "Range": rng,
                "Mean": mean,
                "Count": count,
                "StartIndex": -1,
                "EndIndex": -1,
            }
        )
    return cycles


def plot_level_crossing_cycles(
    time_data: np.ndarray,
    signal: np.ndarray,
    levels: np.ndarray,
    cycles: List[dict],
    output_path: str,
    bins: int = 20,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, color="tab:blue", linewidth=1, label="Signal")
    for L in levels:
        ax.axhline(L, color="tab:gray", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Time")
    ax.set_ylabel("Signal")
    ax.set_title("Level-Crossing Cycle Counting - Signal and Levels")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    means = [c["Mean"] for c in cycles]
    counts = [c["Count"] for c in cycles]
    if len(means) > 0 and sum(counts) > 0:
        hist_ax.bar(
            means,
            counts,
            width=[c["Range"] for c in cycles],
            align="edge",
            color="tab:blue",
            edgecolor="black",
        )
    hist_ax.set_xlabel("Level (mean of band)")
    hist_ax.set_ylabel("Upward crossing count")
    hist_ax.set_title("Level-Crossing Count by Level")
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
    plot_path: str = "level_crossing_cycles.png",
    bins: int = 20,
    sort_by: Optional[str] = None,
    n_levels: int = 20,
    levels: Optional[Union[np.ndarray, List[float]]] = None,
    lower_reference: Optional[float] = None,
    upper_reference: Optional[float] = None,
) -> List[dict]:
    """
    Convenience wrapper to run the full level-crossing cycle counting workflow.

    PIPELINE
      1) Define levels (from references, explicit levels, or signal min/max)
      2) Count upward crossings at each level
      3) Optionally export to CSV and/or generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values (stress, strain, load, etc.).

      do_plot : bool
          If True, generates signal + levels plot and crossing-count histogram.

      output_csv : str or None
          If set, save cycle counts to this CSV file.

      append_csv : str or None
          If set, append results to this CSV.

      plot_path : str
          Path for the main plot image (histogram gets _hist suffix).

      bins : int
          Ignored for level-crossing (levels define bins); kept for API consistency.

      sort_by : str or None
          If "Range" or "Mean", sort rows by that column before export.

      n_levels : int
          Number of level bands (n_levels + 1 boundaries). Used when levels
          is None (with references or signal min/max).

      levels : array-like or None
          Level boundaries. If set, overrides n_levels and reference values.

      lower_reference : float or None
          Lower reference stress/strain level. Used only if levels is None.
          If both lower_reference and upper_reference are set, levels are
          built between them; otherwise levels use signal.min() and signal.max().

      upper_reference : float or None
          Upper reference stress/strain level. Used only if levels is None.
          Must be set together with lower_reference to use reference-based levels.

    OUTPUT
      cycles : list of dicts with keys Range, Mean, Count, StartIndex, EndIndex
          Count = upward crossing count at that level band; StartIndex/EndIndex = -1.

    EXAMPLE
      # Using reference stress/strain levels (e.g. -100 to 100 MPa):
      cycles = run(time, signal, lower_reference=-100.0, upper_reference=100.0, n_levels=20)
      # Using full signal range (default):
      cycles = run(time, signal, n_levels=20)
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")
    if signal.size == 0:
        raise ValueError("signal must be non-empty")
    if (lower_reference is None) != (upper_reference is None):
        raise ValueError("lower_reference and upper_reference must both be set or both be None")
    if lower_reference is not None and upper_reference is not None and lower_reference >= upper_reference:
        raise ValueError("lower_reference must be less than upper_reference")

    if levels is not None:
        levels = np.asarray(levels, dtype=float).ravel()
    elif lower_reference is not None and upper_reference is not None:
        levels = np.linspace(lower_reference, upper_reference, n_levels + 1)
    else:
        levels = np.linspace(signal.min(), signal.max(), n_levels + 1)

    cycles = level_crossing_cycle_counting(
        signal,
        levels=levels,
        n_levels=n_levels,
        lower_reference=lower_reference,
        upper_reference=upper_reference,
    )

    if output_csv:
        export_cycles(cycles, output_csv, append_csv=append_csv, sort_by=sort_by)

    if do_plot:
        plot_level_crossing_cycles(time, signal, levels, cycles, plot_path, bins=bins)

    return cycles
