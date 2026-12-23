import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

def turning_points_with_index(x: np.ndarray):
    """
    Extract turning points (local maxima/minima) from a 1D signal and return
    both their indices (w.r.t. the original signal) and their values.

    INPUT
      x : array-like, shape (N,) or (N,1)
          1D signal values (e.g., stress, strain, load, displacement).
          Can be list, tuple, or numpy array.

          Examples:
            x = [0, 1, -1, 2, -2, 1]
            x = np.sin(np.linspace(0, 4*np.pi, 500))
            x = stress_time_history  # from FEA or test data

    OUTPUT
      tp_idx : np.ndarray of int
          Indices of turning points in the ORIGINAL signal x.

      tp_val : np.ndarray of float
          Signal values at the turning points.

    NOTES
      - Consecutive duplicate values are removed before detecting turning points.
      - First and last points are always included.
      - Output is suitable for direct input into rainflow counting.

    EXAMPLE
      tp_idx, tp_val = turning_points_with_index(signal)
    """

    try:
        x = np.asarray(x, dtype=float).ravel()
        n = x.size
        if n == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        keep = np.ones(n, dtype=bool)
        keep[1:] = x[1:] != x[:-1]
        idx_map = np.nonzero(keep)[0]
        xc = x[keep]

        if xc.size <= 2:
            return idx_map.astype(int), xc.astype(float)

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
    
def plot_rainflow_hist_3d(
    cycles: List[Tuple[float, float, float]],
    nbins_range: int = 20,
    nbins_mean: int = 20
):
    """
    Plot a 3D rainflow histogram with:
      X-axis = cycle range
      Y-axis = cycle mean
      Z-axis = weighted cycle count

    INPUTS
      cycles : list of (range, mean, count)
          Output from rainflow_4point().
          count should be 1.0 (full) or 0.5 (half).

          Example:
            cycles = [(12.5, 3.1, 1.0), (4.2, -1.0, 0.5), ...]

      nbins_range : int
          Number of histogram bins along cycle range axis.

      nbins_mean : int
          Number of histogram bins along cycle mean axis.

    NOTES
      - Internally uses a weighted 2D histogram (range vs mean).
      - Bars represent accumulated cycle counts.
      - Intended for exploratory fatigue visualization (not standards reporting).

    EXAMPLE
      plot_rainflow_hist_3d(cycles, nbins_range=25, nbins_mean=25)
    """
    try:
        from mpl_toolkits.mplot3d import Axes3D

        if len(cycles) == 0:
            fig = plt.figure(figsize=(9, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.set_title("3D Rainflow Histogram (no cycles)")
            ax.set_xlabel("Range")
            ax.set_ylabel("Mean")
            ax.set_zlabel("Count")
            plt.tight_layout()
            plt.show()
            return

        ranges = np.array([c[0] for c in cycles], dtype=float)
        means = np.array([c[1] for c in cycles], dtype=float)
        weights = np.array([c[2] for c in cycles], dtype=float)

        # 2D weighted histogram over (range, mean)
        H, xedges, yedges = np.histogram2d(
            ranges, means,
            bins=[nbins_range, nbins_mean],
            weights=weights
        )

        # Bar3D requires bar positions and sizes
        xcent = 0.5 * (xedges[:-1] + xedges[1:])
        ycent = 0.5 * (yedges[:-1] + yedges[1:])
        dx = np.diff(xedges)
        dy = np.diff(yedges)

        # Create grid of bar positions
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

        # Only draw non-zero bins (cleaner)
        mask = dz > 0
        ax.bar3d(xpos[mask], ypos[mask], zpos[mask], dxm[mask], dym[mask], dz[mask], shade=True)

        ax.set_title("Rainflow 3D Histogram (Range vs Mean, Height=Count)")
        ax.set_xlabel("Cycle Range")
        ax.set_ylabel("Cycle Mean")
        ax.set_zlabel("Count")
        plt.tight_layout()
        plt.show()

    except Exception as e:
        raise RuntimeError(f"plot_rainflow_hist_3d failed: {e}") from e


def plot_rainflow_3point(
    time: np.ndarray,
    signal: np.ndarray,
    cycles: List[Tuple[float, float, float]],
    nbins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 20,
    nbins_mean_3d: int = 20,
):
    """
    Generate standard rainflow diagnostic plots.

    PLOTS GENERATED
      1) Time history with turning points and extracted cycles
      2) Cycle range histogram (ALWAYS generated)
      3) Optional 3D histogram (range vs mean vs count)

    INPUTS
      time : array-like, shape (N,)
          Time vector corresponding to signal samples.
          Units arbitrary (seconds, cycles, indices).

          Example:
            time = np.linspace(0, 10, 500)

      signal : array-like, shape (N,)
          Signal values (stress, strain, load, etc.).

          Example:
            signal = stress_time_history

      cycles : list of (range, mean, count)
          Output from rainflow_3point().

      nbins : int
          Number of bins for the range histogram.

      plot_3d_hist : bool
          If True, generates 3D histogram (range vs mean).

      nbins_range_3d : int
          Number of bins for range axis in 3D plot.

      nbins_mean_3d : int
          Number of bins for mean axis in 3D plot.

    NOTES
      - Turning points are recomputed internally for visualization.
      - Cycle bars are plotted to the right of the time history.
      - Half cycles are labeled explicitly.

    EXAMPLE
      plot_rainflow_3point(time, signal, cycles, plot_3d_hist=True)
    """

    try:
        time = np.asarray(time, dtype=float).ravel()
        signal = np.asarray(signal, dtype=float).ravel()

        if time.size != signal.size:
            raise ValueError("time and signal must have the same length")

        tp_idx, tp_val = turning_points_with_index(signal)
        cycles_sorted = sorted(cycles, key=lambda c: c[0], reverse=True)

        # ---- Plot 1 ----
        plt.figure(figsize=(12, 5))
        plt.plot(time, signal, linewidth=1, label="Signal")
        plt.scatter(time[tp_idx], tp_val, s=70, facecolors="none",
                    edgecolors="k", label="Turning points (4-pt input)")

        tspan = (time[-1] - time[0]) if time.size > 1 else 1.0
        x0 = time[-1] + 0.05 * tspan
        dx = 0.02 * tspan

        '''
        for i, (R, M, count) in enumerate(cycles_sorted):
            a = 0.5 * R
            y1, y2 = M - a, M + a
            xc = x0 + i * dx

            plt.plot([xc, xc], [y1, y2], linewidth=2)
            plt.plot([xc - 0.01 * tspan, xc + 0.01 * tspan], [y1, y1], linewidth=2)
            plt.plot([xc - 0.01 * tspan, xc + 0.01 * tspan], [y2, y2], linewidth=2)

            if count == 0.5:
                plt.text(xc + 0.005 * tspan, M, "1/2", va="center", fontsize=10)
        '''        


        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Time")
        plt.ylabel("Signal value")
        plt.title("4-Point Rainflow: Signal, Turning Points, and Cycles")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

        # ---- Plot 2: Range histogram (ALWAYS) ----
        plt.figure(figsize=(8, 4))
        if len(cycles) == 0:
            plt.title("Rainflow Range Histogram (no cycles)")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()
        else:
            ranges = np.array([c[0] for c in cycles], dtype=float)
            weights = np.array([c[2] for c in cycles], dtype=float)  # 1.0 full, 0.5 half
            hist, bin_edges = np.histogram(ranges, bins=nbins, weights=weights)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_widths = np.diff(bin_edges)

            plt.bar(bin_centers, hist, width=bin_widths, align="center", edgecolor="k")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.title("Rainflow Range Histogram")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()

        # ---- Plot 3: Optional 3D histogram ----
        if plot_3d_hist:
            plot_rainflow_hist_3d(cycles, nbins_range=nbins_range_3d, nbins_mean=nbins_mean_3d)

    except Exception as e:
        raise RuntimeError(f"plot_rainflow_3point failed: {e}") from e

def rainflow_3point(tp: np.ndarray) -> List[Tuple[float, float, float]]:
    """
    ASTM E1049-85 3-point rainflow counting on a sequence of turning points.

    INPUT
      tp : array-like, shape (M,)
          Turning-point values ONLY (not full signal).
          Typically tp_val from turning_points_with_index().

    OUTPUT
      cycles : list of tuples (range, mean, count)
          range : float
              Peak-to-peak cycle range |x2 - x1| for the closed segment
          mean : float
              Cycle mean value (x1 + x2)/2
          count : float
              1.0 for full cycle
              0.5 for half cycle (residuals at the end)

    ASTM E1049-85 (3-point) STACK RULE
      Push reversals onto a stack. While stack has >= 3 points:
        Let S1, S2, S3 be the last three points on the stack.
        R1 = |S2 - S1|
        R2 = |S3 - S2|
        If R2 >= R1:
            count a FULL cycle for (S1, S2) with range R1 and mean (S1+S2)/2
            remove S1 and S2 from the stack
        else:
            stop checking until a new point arrives
      After processing all points, remaining adjacent pairs form HALF cycles.
    """
    try:
        tp = np.asarray(tp, dtype=float).ravel()
        if tp.size < 2:
            return []

        stack: List[float] = []
        cycles: List[Tuple[float, float, float]] = []

        def rng(a, b): return abs(b - a)
        def mean(a, b): return 0.5 * (a + b)

        for x in tp:
            stack.append(float(x))

            # ASTM 3-point closure rule
            while len(stack) >= 3:
                S1, S2, S3 = stack[-3], stack[-2], stack[-1]
                R1 = rng(S1, S2)
                R2 = rng(S2, S3)

                # ASTM: close when the newer segment is >= the previous
                if R2 >= R1:
                    cycles.append((R1, mean(S1, S2), 1.0))
                    # remove S1 and S2, keep S3
                    del stack[-3:-1]
                else:
                    break

        # Residual half cycles
        for i in range(len(stack) - 1):
            R = rng(stack[i], stack[i + 1])
            M = mean(stack[i], stack[i + 1])
            cycles.append((R, M, 0.5))

        return cycles

    except Exception as e:
        raise RuntimeError(f"rainflow_3point failed: {e}") from e
    
def run_rainflow_3point(
    time: np.ndarray,
    signal: np.ndarray,
    do_plot: bool = True,
    nbins: int = 10,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 10,
    nbins_mean_3d: int = 10,
):
    """
    Convenience wrapper to run the full 3-point rainflow workflow.

    INPUTS
      time : array-like, shape (N,)
      signal : array-like, shape (N,)
      do_plot : bool
      nbins : int
      plot_3d_hist : bool
      nbins_range_3d : int
      nbins_mean_3d : int

    OUTPUT
      cycles : list of (range, mean, count)

    EXAMPLE
      time, signal = read_rainflow_csv("Accelerator.csv")
      cycles3 = run_rainflow_3point(time, signal, do_plot=True, plot_3d_hist=True)
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")

    tp_idx, tp_val = turning_points_with_index(signal)
    cycles = rainflow_3point(tp_val)

    if do_plot:
        plot_rainflow_3point(
            time, signal, cycles,
            nbins=nbins,
            plot_3d_hist=plot_3d_hist,
            nbins_range_3d=nbins_range_3d,
            nbins_mean_3d=nbins_mean_3d,
        )

    return cycles

