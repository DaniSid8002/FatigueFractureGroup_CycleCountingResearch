import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt


def plot_cycle_hist_2d(
    cycles,
    nbins: int = 12,
    title: str = "Cycle Range Histogram",
):
    """
    Plot a 2D weighted histogram of cycle RANGE vs COUNT.

    INPUTS
      cycles : list of (range, mean, count)
          Cycle data from rainflow_4point() or rms_cycles_three_band().

      nbins : int
          Number of bins for the range axis.

      title : str
          Plot title.

    NOTES
      - Uses cycle count as histogram weight.
      - Half cycles (0.5) are automatically handled.
      - Suitable for fatigue summaries and reports.

    EXAMPLE
      plot_cycle_hist_2d(cycles, nbins=12)
    """
    if not cycles:
        plt.figure(figsize=(8, 4))
        plt.title(f"{title} (no cycles)")
        plt.xlabel("Cycle Range")
        plt.ylabel("Count")
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.show()
        return

    ranges = np.array([c[0] for c in cycles], dtype=float)
    weights = np.array([c[2] for c in cycles], dtype=float)

    hist, bin_edges = np.histogram(ranges, bins=nbins, weights=weights)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)

    plt.figure(figsize=(8, 4))
    plt.bar(bin_centers, hist, width=bin_widths, edgecolor="k", align="center")
    plt.xlabel("Cycle Range")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()

def plot_cycle_hist_3d(
    cycles,
    nbins_range: int = 12,
    nbins_mean: int = 12,
    title: str = "Cycle Histogram (Range vs Mean vs Count)",
):
    """
    Plot a 3D weighted histogram of cycle RANGE vs MEAN vs COUNT.

    INPUTS
      cycles : list of (range, mean, count)
          Cycle data from rainflow or RMS methods.

      nbins_range : int
          Number of bins along the range axis.

      nbins_mean : int
          Number of bins along the mean axis.

      title : str
          Plot title.

    NOTES
      - Internally builds a weighted 2D histogram (range, mean).
      - Bar height corresponds to accumulated cycle count.
      - Best kept to ~100–200 total bins to avoid sparsity.

    EXAMPLE
      plot_cycle_hist_3d(cycles, nbins_range=12, nbins_mean=12)
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    if not cycles:
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(f"{title} (no cycles)")
        ax.set_xlabel("Range")
        ax.set_ylabel("Mean")
        ax.set_zlabel("Count")
        plt.tight_layout()
        plt.show()
        return

    ranges = np.array([c[0] for c in cycles], dtype=float)
    means = np.array([c[1] for c in cycles], dtype=float)
    weights = np.array([c[2] for c in cycles], dtype=float)

    H, xedges, yedges = np.histogram2d(
        ranges,
        means,
        bins=[nbins_range, nbins_mean],
        weights=weights,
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
    ax.bar3d(
        xpos[mask],
        ypos[mask],
        zpos[mask],
        dxm[mask],
        dym[mask],
        dz[mask],
        shade=True,
    )

    ax.set_title(title)
    ax.set_xlabel("Cycle Range")
    ax.set_ylabel("Cycle Mean")
    ax.set_zlabel("Count")
    plt.tight_layout()
    plt.show()



def rms_cycles_three_band(
    time: np.ndarray,
    signal: np.ndarray,
    mean_mode: str = "global",
) -> List[Tuple[float, float, float]]:
    """
    RMS-based (3-band) cycle counting from a time history.

    This is an *approximate* cycle counting method commonly used in random-vibration
    fatigue workflows, where the cycle distribution is simplified into 3 bins at:
      Range = 2*RMS, 4*RMS, 6*RMS
    and the number of cycles in each bin is estimated from Gaussian probability bands
    and the total number of cycles estimated via zero-crossings.
    https://support.sw.siemens.com/en-US/okba/AL40952/Random-Fatigue-and-cycle-counting/index.html

    INPUTS
      time : array-like, shape (N,)
          Time vector (seconds or sample index). Must be same length as signal.

          Examples:
            time = np.linspace(0, 10, 5000)
            time = np.arange(N)  # if sample index is good enough

      signal : array-like, shape (N,)
          Signal time history (stress, strain, acceleration, etc.)

          Examples:
            signal = accel_g
            signal = stress_mpa

      mean_mode : str
          How to define the mean for the returned cycles:
            "global"  -> use global mean of signal for all cycles (default)
            "zero"    -> force mean=0.0 for all cycles (common for accel)
            "demean"  -> compute rms about mean, but also report mean=global mean

          In practice:
            - Use "global" or "demean" for stress/strain histories
            - Use "zero" for acceleration-centered signals

    OUTPUT
      cycles : list of (range, mean, count)
          Same tuple format as rainflow_4point():
            range : float  (peak-to-peak range)
            mean  : float
            count : float  (estimated number of cycles in that bin)

          Bins returned:
            (2*RMS, mean, N1)
            (4*RMS, mean, N2)
            (6*RMS, mean, N3)

    METHOD / ASSUMPTIONS
      1) Estimate RMS (std dev) of the signal (about its mean).
      2) Estimate total number of cycles using mean-crossing (zero-crossing) count:
           N_cycles ≈ N_crossings / 2
      3) Allocate cycles into 3 amplitude bands using Gaussian |X| probability bands:
           P(|X|<1σ)      ≈ 0.6827
           P(1σ<|X|<2σ)   ≈ 0.2718
           P(2σ<|X|<3σ)   ≈ 0.0428
         Then assign those probabilities to the 2σ, 4σ, 6σ range bins respectively. 

    NOTES
      - This is not a replacement for rainflow on arbitrary/non-Gaussian histories.
      - Best suited for approximately stationary, Gaussian-like random vibration.
      - If your distribution is strongly non-Gaussian or has transients, prefer rainflow.

    EXAMPLE
      time, signal = read_rainflow_csv("Accelerator.csv")
      cycles_rms = rms_cycles_three_band(time, signal)
      plot_rainflow_4point(time, signal, cycles_rms, plot_3d_hist=True)
    """
    try:
        time = np.asarray(time, dtype=float).ravel()
        signal = np.asarray(signal, dtype=float).ravel()

        if time.size != signal.size:
            raise ValueError("time and signal must have the same length")
        if time.size < 4:
            return []

        mu = float(np.mean(signal))
        x = signal - mu

        # RMS about the mean (i.e., standard deviation). For random vib fatigue, this is typical.
        sigma = float(np.sqrt(np.mean(x * x)))
        if sigma <= 0.0:
            return []

        # Estimate total cycles via mean-crossings of the demeaned signal.
        # Count sign changes (excluding exact zeros robustly).
        y = x.copy()
        eps = 1e-12 * max(1.0, np.max(np.abs(y)))
        y[np.abs(y) < eps] = 0.0

        # Replace zeros by previous nonzero sign (simple and robust)
        sign = np.sign(y)
        for i in range(1, sign.size):
            if sign[i] == 0.0:
                sign[i] = sign[i - 1]
        # If still starts at 0, forward fill
        if sign[0] == 0.0:
            for i in range(1, sign.size):
                if sign[i] != 0.0:
                    sign[0] = sign[i]
                    break

        crossings = int(np.sum(sign[1:] * sign[:-1] < 0))
        n_cycles_total = 0.5 * crossings  # two crossings ≈ one cycle
        if n_cycles_total <= 0:
            return []

        # Gaussian 3-band probabilities (for |X| bands):
        p1 = 0.6827  # |X| < 1σ
        p2 = 0.2718  # 1σ < |X| < 2σ
        p3 = 0.0428  # 2σ < |X| < 3σ
        # (Small remainder beyond 3σ is ignored in 3-band method.)

        # Assign mean for reported cycles
        if mean_mode.lower() == "zero":
            m = 0.0
        else:
            m = mu

        # Convert amplitude kσ to peak-to-peak range 2*kσ:
        cycles = [
            (2.0 * 1.0 * sigma, m, n_cycles_total * p1),
            (2.0 * 2.0 * sigma, m, n_cycles_total * p2),
            (2.0 * 3.0 * sigma, m, n_cycles_total * p3),
        ]

        return cycles

    except Exception as e:
        raise RuntimeError(f"rms_cycles_three_band failed: {e}") from e

def run_rms_cycles_three_band(
    time: np.ndarray,
    signal: np.ndarray,
    do_plot: bool = True,
    nbins_2d: int = 12,
    plot_3d_hist: bool = True,
    nbins_range_3d: int = 12,
    nbins_mean_3d: int = 12,
    mean_mode: str = "global",
):
    """
    One-call RMS (3-band) cycle counting workflow.

    PIPELINE
      1) Validate inputs
      2) Compute RMS-based 3-band cycles
      3) Optionally plot 2D and 3D histograms

    INPUTS
      time : array-like, shape (N,)
          Time vector (seconds, samples, or indices).

          Examples:
            time = np.linspace(0, 10, 5000)
            time = np.arange(N)

      signal : array-like, shape (N,)
          Signal time history (acceleration, stress, strain, load, etc.).

      do_plot : bool
          If True, generate plots.

      nbins_2d : int
          Number of bins for 2D range histogram.

      plot_3d_hist : bool
          If True, generate 3D histogram (range vs mean vs count).

      nbins_range_3d : int
          Number of bins along range axis for 3D histogram.

      nbins_mean_3d : int
          Number of bins along mean axis for 3D histogram.

      mean_mode : str
          Mean handling for cycles:
            "global" -> use global signal mean (default)
            "zero"   -> force mean = 0.0 (recommended for acceleration)
            "demean" -> RMS about mean, report mean = global mean

    OUTPUT
      cycles : list of (range, mean, count)
          RMS-estimated fatigue cycles, compatible with:
            - rainflow plotting utilities
            - RMS/rainflow comparisons
            - Miner / Goodman / Gerber damage models

    EXAMPLE
      time, signal = read_rainflow_csv("Accelerator.csv")

      cycles_rms = run_rms_cycles_three_band(
          time,
          signal,
          mean_mode="zero",
          plot_3d_hist=True
      )
    """
    try:
        time = np.asarray(time, dtype=float).ravel()
        signal = np.asarray(signal, dtype=float).ravel()

        if time.size != signal.size:
            raise ValueError("time and signal must have the same length")
        if time.size < 4:
            return []

        # --- RMS 3-band cycle counting ---
        cycles = rms_cycles_three_band(
            time,
            signal,
            mean_mode=mean_mode,
        )

        # --- Plotting ---
        if do_plot:
            plot_cycle_hist_2d(
                cycles,
                nbins=nbins_2d,
                title="RMS 3-Band Cycle Range Histogram",
            )

            if plot_3d_hist:
                plot_cycle_hist_3d(
                    cycles,
                    nbins_range=nbins_range_3d,
                    nbins_mean=nbins_mean_3d,
                    title="RMS 3-Band Cycle Histogram (Range vs Mean vs Count)",
                )

        return cycles

    except Exception as e:
        raise RuntimeError(f"run_rms_cycles_three_band failed: {e}") from e
