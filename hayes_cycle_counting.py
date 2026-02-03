# Title: Fatigue Cycle Counting - Hayes Range-Pair
# Version: 1
# Date: 2026-02-01
# Language: Python
# Platform: Local CLI (Python script)
#
# Description: This code performs fatigue cycle counting using the Hayes
# range-pair method (ASTM E1049 style). It reads time-series load data from
# a CSV file, identifies turning points, counts half and full cycles, and
# provides CSV outputs plus optional visualizations.
#
# Sources: This code is based on standard fatigue analysis techniques that
# come from ASTM sources and related literature. Code modifications and some
# writing done by Google Collab AI Assistant Gemini.
#
# Authors: Daniyal Siddiquie and Ali P. Gordon
#
# Code Outline:
# 1. Import necessary libraries.
# 2. Load data from a CSV file.
# 3. Extract turning points (peaks and valleys).
# 4. Perform Hayes range-pair counting:
#    - Use a stack-based comparison of adjacent ranges.
#    - Count full cycles and half cycles.
#    - Store range, mean, and index information per cycle.
# 5. Export cycle results to CSV (optionally append).
# 6. Generate plots (optional):
#    - Signal with turning points and cycle markers.
#    - Histogram of cycle ranges.
# 7. Record end time and print timing results.
#
# Input: A CSV file with at least two columns: 'Time' and 'Signal'.
# Output:
# - hayes_cycles.csv: DataFrame of cycles with range, mean, and count.
# - hayes_cycles.png: Signal plot with cycles (optional).
# - hayes_cycles_hist.png: Histogram of cycle ranges (optional).

import argparse
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _normalize_columns(df):
    cols = {c.lower(): c for c in df.columns}
    if "time" in cols and "signal" in cols:
        return cols["time"], cols["signal"]
    if len(df.columns) >= 2:
        return df.columns[0], df.columns[1]
    raise ValueError("CSV must contain at least two columns (Time, Signal).")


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


def hayes_cycle_counting(tp_idx, tp_val):
    """
    Hayes range-pair cycle counting (ASTM E1049 interpretation).
    Returns list of dicts with range, mean, count, start_idx, end_idx.
    """
    cycles = []
    stack_idx = []
    stack_val = []

    for idx, val in zip(tp_idx, tp_val):
        stack_idx.append(int(idx))
        stack_val.append(float(val))

        while len(stack_val) >= 3:
            x = abs(stack_val[-2] - stack_val[-3])
            y = abs(stack_val[-1] - stack_val[-2])
            if y < x:
                break

            mean = 0.5 * (stack_val[-2] + stack_val[-3])
            count = 0.5 if len(stack_val) == 3 else 1.0
            cycles.append(
                {
                    "Range": x,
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


def plot_hayes_cycles(time_data, signal, tp_idx, tp_val, cycles, output_path, bins=20):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_data, signal, color="black", linewidth=1, label="Signal")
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
    ax.set_title("Hayes Cycle Counting - Turning Points and Cycles")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    ranges = [c["Range"] for c in cycles]
    hist_ax.hist(ranges, bins=bins, color="tab:gray", edgecolor="black")
    hist_ax.set_xlabel("Cycle Range")
    hist_ax.set_ylabel("Count")
    hist_ax.set_title("Hayes Cycle Range Histogram")
    hist_fig.tight_layout()
    hist_fig.savefig(_add_suffix(output_path, "_hist"), dpi=150)
    plt.close(hist_fig)


def _add_suffix(path, suffix):
    if "." not in path:
        return f"{path}{suffix}"
    base, ext = path.rsplit(".", 1)
    return f"{base}{suffix}.{ext}"


def export_cycles(cycles, output_csv, append_csv=None):
    df_cycles = pd.DataFrame(cycles, columns=["Range", "Mean", "Count", "StartIndex", "EndIndex"])
    df_cycles.to_csv(output_csv, index=False)
    if append_csv:
        header = not pd.io.common.file_exists(append_csv)
        df_cycles.to_csv(append_csv, mode="a", header=header, index=False)
    return df_cycles


def main():
    parser = argparse.ArgumentParser(description="Hayes cycle counting on time-series data.")
    parser.add_argument("csv_path", help="Path to CSV file with Time and Signal columns.")
    parser.add_argument("--output-csv", default="hayes_cycles.csv", help="Output CSV file.")
    parser.add_argument("--append-csv", default=None, help="Append results to this CSV.")
    parser.add_argument("--plot", action="store_true", help="Generate plots.")
    parser.add_argument("--plot-path", default="hayes_cycles.png", help="Plot image path.")
    parser.add_argument("--bins", type=int, default=20, help="Histogram bins.")
    args = parser.parse_args()

    start_time = time.time()

    df = pd.read_csv(args.csv_path)
    time_col, signal_col = _normalize_columns(df)
    time_data = df[time_col].to_numpy()
    signal = df[signal_col].to_numpy()

    if len(time_data) != len(signal):
        raise ValueError("Time and Signal lengths do not match.")
    if len(signal) == 0:
        raise ValueError("Signal is empty.")

    tp_idx, tp_val = turning_points_with_index(signal)
    cycles = hayes_cycle_counting(tp_idx, tp_val)
    export_cycles(cycles, args.output_csv, args.append_csv)

    if args.plot:
        plot_hayes_cycles(time_data, signal, tp_idx, tp_val, cycles, args.plot_path, bins=args.bins)

    elapsed = time.time() - start_time
    print(f"Processed {len(signal)} points, extracted {len(cycles)} cycles in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
