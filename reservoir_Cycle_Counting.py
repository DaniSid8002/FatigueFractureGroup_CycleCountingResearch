# -*- coding: utf-8 -*-
"""
Reservoir cycle counting (diagram-based method)

See: https://www.scribd.com/document/767686257/BS-5400-Part-10-1980-Steel-concrete-and-composite-bridges-Part-10-Code-of-practice-for-fatigue
     https://iesl.lk/SLEN/60/Fatigue_Damage_Assessment_of_Steel_Structures.php

Implements the reservoir counting approach shown in classical fatigue
literature, where:

1) The "main reservoir" is defined as the stress history between the
   first and second occurrence of the highest peak.
2) The deepest minimum is drained first to give the largest stress range.
3) Smaller sub-reservoirs are then identified and drained sequentially.
4) Each drained reservoir produces ONE full fatigue cycle.

Output format:
    (range, mean, count)
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple



def turning_points_with_index(x: np.ndarray):
    """
    Extract turning points (local maxima and minima) from a 1D signal.

    INPUT
      x : array-like, shape (N,)
          Signal values (stress, strain, load, etc.)

    OUTPUT
      tp_idx : np.ndarray of int
          Indices of turning points in the ORIGINAL signal.

      tp_val : np.ndarray of float
          Values of the signal at those turning points.

    NOTES
      - Consecutive duplicate values are removed.
      - First and last points are always included.
      - Output is suitable for rainflow or reservoir counting.
    """
    try:
        x = np.asarray(x, dtype=float).ravel()
        n = x.size
        if n == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        # Remove consecutive duplicates
        keep = np.ones(n, dtype=bool)
        keep[1:] = x[1:] != x[:-1]
        idx_map = np.nonzero(keep)[0]
        xc = x[keep]

        if xc.size <= 2:
            return idx_map.astype(int), xc.astype(float)

        # Identify local extrema
        tp_idx_c = [0]
        for i in range(1, len(xc) - 1):
            if (xc[i] > xc[i - 1] and xc[i] >= xc[i + 1]) or \
               (xc[i] < xc[i - 1] and xc[i] <= xc[i + 1]):
                tp_idx_c.append(i)
        tp_idx_c.append(len(xc) - 1)

        tp_idx = idx_map[np.array(tp_idx_c, dtype=int)]
        tp_val = x[tp_idx]
        return tp_idx, tp_val

    except Exception as e:
        raise RuntimeError(f"turning_points_with_index failed: {e}") from e
    


def _simplify_to_turning_points(seq: np.ndarray) -> np.ndarray:
    """
    Recompute turning points for a short sequence.

    INPUT
      seq : array-like
          Sequence after removing a drained minimum.

    OUTPUT
      simplified : np.ndarray
          New turning-point sequence with monotonic runs collapsed.

    NOTES
      - Required after deleting points to maintain correct extrema.
      - Keeps endpoints.
    """
    seq = np.asarray(seq, dtype=float).ravel()
    if seq.size <= 2:
        return seq

    _, val = turning_points_with_index(seq)
    return val

def prune_monotonic_points(seq: np.ndarray) -> np.ndarray:
    """
    Remove points that are strictly monotonic between their neighbors:
      if a <= b <= c OR a >= b >= c, then b is redundant.

    INPUT
      seq : array-like, shape (M,)
          Sequence of values (typically main-reservoir turning points)

    OUTPUT
      pruned : np.ndarray
          Sequence with redundant monotonic interior points removed.

    NOTES
      - This is gentler than recomputing turning points from scratch.
      - It preserves true saddles/valleys needed for reservoir spill levels.
    """
    x = np.asarray(seq, dtype=float).ravel().tolist()
    if len(x) < 3:
        return np.asarray(x, dtype=float)

    changed = True
    while changed and len(x) >= 3:
        changed = False
        i = 1
        while i < len(x) - 1:
            a, b, c = x[i - 1], x[i], x[i + 1]
            if (a <= b <= c) or (a >= b >= c):
                del x[i]
                changed = True
                # step back to re-check local neighborhood
                i = max(i - 1, 1)
            else:
                i += 1

    return np.asarray(x, dtype=float)



def extract_main_reservoir(tp_val: np.ndarray) -> np.ndarray:
    """
    Extract the MAIN RESERVOIR loop (a...a) between the first and second
    occurrence of the GLOBAL MAXIMUM, and ALWAYS return it explicitly closed.

    OUTPUT always has loop[0] == loop[-1] and the last point is the closure duplicate.
    """
    tp = np.asarray(tp_val, dtype=float).ravel()
    if tp.size < 2:
        return tp

    mx = np.max(tp)
    occ = np.where(tp == mx)[0]

    if occ.size >= 2:
        i0, i1 = int(occ[0]), int(occ[1])
        loop = tp[i0:i1 + 1].copy()

        # ALWAYS make closure explicit by appending the first point
        loop = np.concatenate([loop, [loop[0]]])
        return loop

    return tp



from typing import List, Tuple
import numpy as np


def reservoir_count(tp_loop: np.ndarray) -> List[Tuple[float, float, float]]:
    """
    Correct 1D basin/saddle logic:
      - Basins are born at local minima.
      - Basins merge at local maxima (saddles). When two basins merge at a saddle of height S,
        the basin with the higher birth level dies and contributes one cycle range (S - birth).
      - Finally, the surviving (deepest) basin drains to the roof sigma_max: (sigma_max - global_min).

    Output is sorted descending range, with duplicates retained.
    """
    tp = np.asarray(tp_loop, dtype=float).ravel()
    if tp.size < 3:
        return []

    # If explicitly closed (a...a), drop the duplicate endpoint
    if tp.size >= 2 and tp[0] == tp[-1]:
        tp = tp[:-1].copy()

    # Remove consecutive duplicates
    if tp.size >= 2:
        keep = np.ones(tp.size, dtype=bool)
        keep[1:] = tp[1:] != tp[:-1]
        tp = tp[keep]

    if tp.size < 3:
        return []

    sigma_max = float(np.max(tp))

    # Roof clipping: joining line between equal highest peaks is horizontal at sigma_max
    tp = np.minimum(tp, sigma_max).copy()

    # Ensure endpoints are roof peaks (main loop a...a)
    tp[0] = sigma_max
    tp[-1] = sigma_max

    n = tp.size
    active = np.zeros(n, dtype=bool)

    # Union-find over BASINS (components)
    parent = np.full(n, -1, dtype=int)
    birth_val = np.full(n, np.nan, dtype=float)   # basin minimum (birth)
    birth_idx = np.full(n, -1, dtype=int)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def make_basin(i: int):
        parent[i] = i
        birth_val[i] = tp[i]
        birth_idx[i] = i

    cycles: List[Tuple[float, float, float]] = []

    def emit(top: float, bottom: float):
        R = float(top - bottom)
        if R > 0:
            M = 0.5 * (top + bottom)
            cycles.append((R, M, 1.0))

    def merge_basins(a_root: int, b_root: int, saddle: float):
        ra, rb = find(a_root), find(b_root)
        if ra == rb:
            return

        ba, bb = float(birth_val[ra]), float(birth_val[rb])

        # basin with higher birth dies at saddle (ties -> later index dies)
        if (ba > bb) or (ba == bb and birth_idx[ra] > birth_idx[rb]):
            dead, live = ra, rb
        else:
            dead, live = rb, ra

        emit(saddle, float(birth_val[dead]))
        parent[dead] = live

    def is_local_min(i: int) -> bool:
        if i <= 0 or i >= n - 1:
            return False
        return (tp[i] <= tp[i - 1]) and (tp[i] <= tp[i + 1])

    # Sweep from low to high (stable by index)
    order = sorted(range(n), key=lambda i: (tp[i], i))

    for i in order:
        active[i] = True

        # Basins are born ONLY at local minima
        if is_local_min(i):
            make_basin(i)

        left_active = (i - 1 >= 0 and active[i - 1])
        right_active = (i + 1 < n and active[i + 1])

        # If i connects two active sides, i is a saddle: merge the basins on left and right
        if left_active and right_active:
            # find nearest basin roots on each side by walking to the closest active basin node
            # (in 1D turning-point sequences, the nearest basin node is typically immediately adjacent trough,
            # but we handle generic cases)
            def nearest_basin_root(j: int, step: int) -> int | None:
                while 0 <= j < n:
                    if active[j] and parent[j] == j:  # basin root
                        return j
                    j += step
                return None

            left_root = nearest_basin_root(i - 1, -1)
            right_root = nearest_basin_root(i + 1, +1)

            if left_root is not None and right_root is not None:
                merge_basins(left_root, right_root, float(tp[i]))

    # Surviving basin drains to roof (main reservoir ?v1)
    basin_roots = [i for i in range(n) if parent[i] == i]  # roots that exist
    if basin_roots:
        # surviving basin is the one with lowest birth
        basin_roots.sort(key=lambda r: (birth_val[r], birth_idx[r]))
        survivor = basin_roots[0]
        emit(sigma_max, float(birth_val[survivor]))

    cycles.sort(key=lambda c: c[0], reverse=True)
    return cycles




# ----------------------------
# 3D histogram
# ----------------------------
def plot_reservoir_hist_3d(
    cycles: List[Tuple[float, float, float]],
    nbins_range: int = 20,
    nbins_mean: int = 20
):
    try:
        from mpl_toolkits.mplot3d import Axes3D

        if len(cycles) == 0:
            fig = plt.figure(figsize=(9, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.set_title("3D Reservoir Histogram (no cycles)")
            ax.set_xlabel("Range")
            ax.set_ylabel("Mean")
            ax.set_zlabel("Count")
            plt.tight_layout()
            plt.show()
            return

        ranges = np.array([c[0] for c in cycles], dtype=float)
        means  = np.array([c[1] for c in cycles], dtype=float)
        weights = np.array([c[2] for c in cycles], dtype=float)

        H, xedges, yedges = np.histogram2d(
            ranges, means,
            bins=[nbins_range, nbins_mean],
            weights=weights
        )

        xcent = 0.5 * (xedges[:-1] + xedges[1:])
        ycent = 0.5 * (yedges[:-1] + yedges[1:])
        dx = np.diff(xedges)
        dy = np.diff(yedges)

        xpos, ypos = np.meshgrid(xcent, ycent, indexing="ij")
        xpos = xpos.ravel()
        ypos = ypos.ravel()

        zpos = np.zeros_like(xpos)
        dz = H.ravel()

        dxm, dym = np.meshgrid(dx, dy, indexing="ij")
        dxm = dxm.ravel()
        dym = dym.ravel()

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        mask = dz > 0
        ax.bar3d(xpos[mask], ypos[mask], zpos[mask], dxm[mask], dym[mask], dz[mask], shade=True)

        ax.set_title("Reservoir 3D Histogram (Range vs Mean, Height=Count)")
        ax.set_xlabel("Cycle Range")
        ax.set_ylabel("Cycle Mean")
        ax.set_zlabel("Count")
        plt.tight_layout()
        plt.show()

    except Exception as e:
        raise RuntimeError(f"plot_reservoir_hist_3d failed: {e}") from e


# ----------------------------
# Plot wrapper
# ----------------------------
def plot_reservoir(
    time: np.ndarray,
    signal: np.ndarray,
    cycles: List[Tuple[float, float, float]],
    nbins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 20,
    nbins_mean_3d: int = 20,
):
    try:
        time = np.asarray(time, dtype=float).ravel()
        signal = np.asarray(signal, dtype=float).ravel()
        if time.size != signal.size:
            raise ValueError("time and signal must have the same length")

        tp_idx, tp_val = turning_points_with_index(signal)
        tp_loop = extract_main_reservoir(tp_val)

        # Plot 1: Signal + turning points
        plt.figure(figsize=(12, 5))
        plt.plot(time, signal, linewidth=1, label="Signal")
        plt.scatter(time[tp_idx], tp_val, s=70, facecolors="none",
                    edgecolors="k", label="Turning points")

        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Time")
        plt.ylabel("Signal value")
        plt.title("Reservoir (Main Loop a...a): Signal + Turning Points")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Plot 2: Range histogram (always)
        plt.figure(figsize=(8, 4))
        if len(cycles) == 0:
            plt.title("Reservoir Range Histogram (no cycles)")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()
        else:
            ranges = np.array([c[0] for c in cycles], dtype=float)
            weights = np.array([c[2] for c in cycles], dtype=float)
            hist, bin_edges = np.histogram(ranges, bins=nbins, weights=weights)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_widths = np.diff(bin_edges)

            plt.bar(bin_centers, hist, width=bin_widths, align="center", edgecolor="k")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.title("Reservoir Range Histogram")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()

        # Plot 3: optional 3D
        if plot_3d_hist:
            plot_reservoir_hist_3d(cycles, nbins_range=nbins_range_3d, nbins_mean=nbins_mean_3d)

    except Exception as e:
        raise RuntimeError(f"plot_reservoir failed: {e}") from e


# ----------------------------
# Runner
# ----------------------------
def run_reservoir(
    time: np.ndarray,
    signal: np.ndarray,
    do_plot: bool = True,
    nbins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 20,
    nbins_mean_3d: int = 20,
):
    """
    Convenience wrapper to run the full DIAGRAM-style reservoir workflow.

    PIPELINE
      1) Extract turning points from signal
      2) Extract main reservoir loop (a...a)
      3) Perform diagram-style reservoir counting
      4) Optionally generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values (stress, strain, etc.).

      do_plot : bool
          If True, generates all enabled plots.

      nbins : int
          Number of bins for range histogram.

      plot_3d_hist : bool
          Enable 3D reservoir histogram.

      nbins_range_3d : int
          Range bins for 3D histogram.

      nbins_mean_3d : int
          Mean bins for 3D histogram.

    OUTPUT
      cycles : list of (range, mean, count)
          Reservoir-counted cycles suitable for fatigue damage analysis.

    EXAMPLE
      cycles = run_reservoir_diagram(
          time,
          stress,
          do_plot=True,
          plot_3d_hist=True
      )
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")

    # 1) Turning points
    tp_idx, tp_val = turning_points_with_index(signal)

    # 2) Main reservoir extraction (a…a)
    tp_loop = extract_main_reservoir(tp_val)

    # 3) Reservoir counting (diagram method)
    cycles = reservoir_count(tp_loop)

    # 4) Optional plots
    if do_plot:
        plot_reservoir(
            time,
            signal,
            cycles,
            nbins=nbins,
            plot_3d_hist=plot_3d_hist,
            nbins_range_3d=nbins_range_3d,
            nbins_mean_3d=nbins_mean_3d,
        )

    return cycles



