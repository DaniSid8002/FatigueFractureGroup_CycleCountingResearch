import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any


def turning_points_with_index(x: np.ndarray):
    """
    Extract turning points (local maxima/minima) from a 1D signal and return
    both their indices (w.r.t. the original signal) and their values.
    """
    try:
        x = np.asarray(x, dtype=float).ravel()
        if x.size == 0:
            return np.array([], dtype=int), np.array([], dtype=float)
        if x.size == 1:
            return np.array([0], dtype=int), x.copy()

        keep = np.ones(len(x), dtype=bool)
        keep[1:] = x[1:] != x[:-1]
        xc = x[keep]
        idx_map = np.nonzero(keep)[0]

        if xc.size == 1:
            return np.array([idx_map[0]], dtype=int), np.array([xc[0]], dtype=float)

        tp_idx_c = [0]
        for i in range(1, len(xc) - 1):
            if (xc[i] > xc[i - 1] and xc[i] >= xc[i + 1]) or \
               (xc[i] < xc[i - 1] and xc[i] <= xc[i + 1]):
                tp_idx_c.append(i)
        tp_idx_c.append(len(xc) - 1)

        tp_idx = idx_map[np.array(tp_idx_c, dtype=int)]
        tp_val = x[tp_idx]
        return tp_idx.astype(int), tp_val.astype(float)

    except Exception as e:
        raise RuntimeError(f"turning_points_with_index failed: {e}") from e


def rainflow_4point(tp: np.ndarray) -> List[Tuple[float, float, float]]:
    """
    4-point rainflow counting used as the cycle source for the Markov matrix.

    OUTPUT
      cycles : list of (range, mean, count)
    """
    try:
        tp = np.asarray(tp, dtype=float).ravel()
        if tp.size < 2:
            return []

        stack: List[float] = []
        cycles: List[Tuple[float, float, float]] = []

        def rng(a, b):
            return abs(b - a)

        def mean(a, b):
            return 0.5 * (a + b)

        for x in tp:
            stack.append(float(x))

            while len(stack) >= 4:
                x1, x2, x3, x4 = stack[-4], stack[-3], stack[-2], stack[-1]
                r1 = rng(x1, x2)
                r2 = rng(x2, x3)
                r3 = rng(x3, x4)

                if (r2 <= r1) and (r2 <= r3):
                    cycles.append((r2, mean(x2, x3), 1.0))
                    del stack[-3]
                    del stack[-2]
                else:
                    break

        for i in range(len(stack) - 1):
            r = rng(stack[i], stack[i + 1])
            m = mean(stack[i], stack[i + 1])
            cycles.append((r, m, 0.5))

        return cycles

    except Exception as e:
        raise RuntimeError(f"rainflow_4point failed: {e}") from e


def markov_matrix_from_cycles(
    cycles: List[Tuple[float, float, float]],
    nbins_range: int = 20,
    nbins_mean: int = 20,
) -> Dict[str, Any]:
    """
    Build a Markov (range-mean) matrix from a cycle list.

    INPUT
      cycles : list of (range, mean, count)
          Typically produced by rainflow_4point().

    OUTPUT
      result : dict with keys
          matrix       : weighted 2D histogram (range x mean)
          range_edges  : histogram edges along range axis
          mean_edges   : histogram edges along mean axis
          cycle_bins   : list of (range_center, mean_center, count)
                        one row per nonzero matrix bin
    """
    try:
        if len(cycles) == 0:
            return {
                "matrix": np.zeros((nbins_range, nbins_mean), dtype=float),
                "range_edges": np.array([0.0, 1.0]),
                "mean_edges": np.array([0.0, 1.0]),
                "cycle_bins": [],
            }

        ranges = np.array([c[0] for c in cycles], dtype=float)
        means = np.array([c[1] for c in cycles], dtype=float)
        weights = np.array([c[2] for c in cycles], dtype=float)

        if np.allclose(ranges.min(), ranges.max()):
            r0 = ranges.min()
            range_edges = np.linspace(r0 - 0.5, r0 + 0.5, nbins_range + 1)
        else:
            range_edges = np.linspace(ranges.min(), ranges.max(), nbins_range + 1)

        if np.allclose(means.min(), means.max()):
            m0 = means.min()
            mean_edges = np.linspace(m0 - 0.5, m0 + 0.5, nbins_mean + 1)
        else:
            mean_edges = np.linspace(means.min(), means.max(), nbins_mean + 1)

        matrix, range_edges, mean_edges = np.histogram2d(
            ranges,
            means,
            bins=[range_edges, mean_edges],
            weights=weights,
        )

        range_centers = 0.5 * (range_edges[:-1] + range_edges[1:])
        mean_centers = 0.5 * (mean_edges[:-1] + mean_edges[1:])

        cycle_bins: List[Tuple[float, float, float]] = []
        for i, rc in enumerate(range_centers):
            for j, mc in enumerate(mean_centers):
                count = float(matrix[i, j])
                if count > 0:
                    cycle_bins.append((float(rc), float(mc), count))

        return {
            "matrix": matrix,
            "range_edges": range_edges,
            "mean_edges": mean_edges,
            "cycle_bins": cycle_bins,
        }

    except Exception as e:
        raise RuntimeError(f"markov_matrix_from_cycles failed: {e}") from e


def plot_markov_hist_3d(
    cycle_bins: List[Tuple[float, float, float]],
    nbins_range: int = 20,
    nbins_mean: int = 20,
):
    """
    Plot a 3D Markov histogram with:
      X-axis = cycle range
      Y-axis = cycle mean
      Z-axis = weighted cycle count
    """
    try:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        if len(cycle_bins) == 0:
            fig = plt.figure(figsize=(9, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.set_title("3D Markov Histogram (no cycles)")
            ax.set_xlabel("Range")
            ax.set_ylabel("Mean")
            ax.set_zlabel("Count")
            plt.tight_layout()
            plt.show()
            return

        ranges = np.array([c[0] for c in cycle_bins], dtype=float)
        means = np.array([c[1] for c in cycle_bins], dtype=float)
        counts = np.array([c[2] for c in cycle_bins], dtype=float)

        if np.allclose(ranges.min(), ranges.max()):
            xedges = np.linspace(ranges.min() - 0.5, ranges.max() + 0.5, nbins_range + 1)
        else:
            xedges = np.linspace(ranges.min(), ranges.max(), nbins_range + 1)

        if np.allclose(means.min(), means.max()):
            yedges = np.linspace(means.min() - 0.5, means.max() + 0.5, nbins_mean + 1)
        else:
            yedges = np.linspace(means.min(), means.max(), nbins_mean + 1)

        h, xedges, yedges = np.histogram2d(
            ranges,
            means,
            bins=[xedges, yedges],
            weights=counts,
        )

        xcent = 0.5 * (xedges[:-1] + xedges[1:])
        ycent = 0.5 * (yedges[:-1] + yedges[1:])
        dx = np.diff(xedges)
        dy = np.diff(yedges)

        xpos, ypos = np.meshgrid(xcent, ycent, indexing="ij")
        xpos = xpos.ravel()
        ypos = ypos.ravel()
        zpos = np.zeros_like(xpos)
        dz = h.ravel()

        dxm, dym = np.meshgrid(dx, dy, indexing="ij")
        dxm = dxm.ravel()
        dym = dym.ravel()

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        mask = dz > 0
        ax.bar3d(xpos[mask], ypos[mask], zpos[mask], dxm[mask], dym[mask], dz[mask], shade=True)

        ax.set_title("Markov 3D Histogram (Range vs Mean, Height=Count)")
        ax.set_xlabel("Cycle Range")
        ax.set_ylabel("Cycle Mean")
        ax.set_zlabel("Count")
        plt.tight_layout()
        plt.show()

    except Exception as e:
        raise RuntimeError(f"plot_markov_hist_3d failed: {e}") from e


def plot_markov_matrix(
    time: np.ndarray,
    signal: np.ndarray,
    cycle_bins: List[Tuple[float, float, float]],
    matrix: np.ndarray,
    range_edges: np.ndarray,
    mean_edges: np.ndarray,
    nbins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 20,
    nbins_mean_3d: int = 20,
):
    """
    Generate standard Markov diagnostic plots.

    PLOTS GENERATED
      1) Time history with turning points
      2) Range histogram from nonzero Markov bins
      3) Optional 3D histogram (range vs mean vs count)
      4) 2D Markov matrix heatmap
    """
    try:
        time = np.asarray(time, dtype=float).ravel()
        signal = np.asarray(signal, dtype=float).ravel()

        if time.size != signal.size:
            raise ValueError("time and signal must have the same length")

        tp_idx, tp_val = turning_points_with_index(signal)

        plt.figure(figsize=(12, 5))
        plt.plot(time, signal, linewidth=1, label="Signal")
        plt.scatter(time[tp_idx], tp_val, s=70, facecolors="none", edgecolors="k", label="Turning points")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Time")
        plt.ylabel("Signal value")
        plt.title("Markov Matrix: Signal and Turning Points")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(8, 4))
        if len(cycle_bins) == 0:
            plt.title("Markov Range Histogram (no cycles)")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()
        else:
            ranges = np.array([c[0] for c in cycle_bins], dtype=float)
            weights = np.array([c[2] for c in cycle_bins], dtype=float)
            hist, bin_edges = np.histogram(ranges, bins=nbins, weights=weights)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_widths = np.diff(bin_edges)

            plt.bar(bin_centers, hist, width=bin_widths, align="center", edgecolor="k")
            plt.xlabel("Cycle Range")
            plt.ylabel("Count")
            plt.title("Markov Range Histogram")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.show()

        plt.figure(figsize=(8, 6))
        extent = [mean_edges[0], mean_edges[-1], range_edges[0], range_edges[-1]]
        plt.imshow(matrix, origin="lower", aspect="auto", extent=extent)
        plt.colorbar(label="Count")
        plt.xlabel("Cycle Mean")
        plt.ylabel("Cycle Range")
        plt.title("Markov Matrix (Range-Mean Matrix)")
        plt.tight_layout()
        plt.show()

        if plot_3d_hist:
            plot_markov_hist_3d(
                cycle_bins,
                nbins_range=nbins_range_3d,
                nbins_mean=nbins_mean_3d,
            )

    except Exception as e:
        raise RuntimeError(f"plot_markov_matrix failed: {e}") from e


def run_markov_matrix(
    time: np.ndarray,
    signal: np.ndarray,
    do_plot: bool = True,
    nbins: int = 20,
    plot_3d_hist: bool = False,
    nbins_range_3d: int = 20,
    nbins_mean_3d: int = 20,
):
    """
    Convenience wrapper to run the full Markov matrix workflow.

    PIPELINE
      1) Extract turning points from signal
      2) Perform 4-point rainflow counting
      3) Bin cycles into a Markov (range-mean) matrix
      4) Optionally generate plots

    INPUTS
      time : array-like, shape (N,)
          Time or sample index vector.

      signal : array-like, shape (N,)
          Signal values (stress, strain, etc.).

      do_plot : bool
          If True, generates all enabled plots.

      nbins : int
          Number of bins for the range histogram and Markov matrix axes.

      plot_3d_hist : bool
          Enable 3D Markov histogram.

      nbins_range_3d : int
          Range bins for 3D histogram.

      nbins_mean_3d : int
          Mean bins for 3D histogram.

    OUTPUT
      cycle_bins : list of (range, mean, count)
          Nonzero Markov matrix bins represented as fatigue-ready rows.
    """
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if time.size != signal.size:
        raise ValueError("time and signal must have the same length")

    _, tp_val = turning_points_with_index(signal)
    cycles = rainflow_4point(tp_val)
    result = markov_matrix_from_cycles(cycles, nbins_range=nbins, nbins_mean=nbins)

    if do_plot:
        plot_markov_matrix(
            time,
            signal,
            result["cycle_bins"],
            result["matrix"],
            result["range_edges"],
            result["mean_edges"],
            nbins=nbins,
            plot_3d_hist=plot_3d_hist,
            nbins_range_3d=nbins_range_3d,
            nbins_mean_3d=nbins_mean_3d,
        )

    return result["cycle_bins"]


if __name__ == "__main__":
    time = np.arange(9, dtype=float)
    signal = np.array([5, 0, 2, -1, 3, 1, 2, 1.5, 5], dtype=float)

    cycles = run_markov_matrix(
        time,
        signal,
        do_plot=True,
        nbins=5,
        plot_3d_hist=True,
        nbins_range_3d=5,
        nbins_mean_3d=5,
    )

    print("Markov matrix bins:")
    for r, m, n in cycles:
        print(f"Range = {r:.3f}, Mean = {m:.3f}, Count = {n:.1f}")
