import numpy as np
import pandas as pd
from typing import Tuple


import numpy as np
import pandas as pd
from typing import Tuple


def read_signalData_csv(
    csv_path: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read a CSV file containing time-history data.

    Assumptions:
      - First column  = time
      - Second column = signal

    Column headers are ignored.

    INPUT
      csv_path : str
          Path to CSV file.

    OUTPUT
      time   : np.ndarray (N,)
      signal : np.ndarray (N,)
    """

    try:
        df = pd.read_csv(csv_path)

        if df.shape[1] < 2:
            raise ValueError(
                "CSV must contain at least two columns (time, signal)."
            )

        time = df.iloc[:, 0].to_numpy(dtype=float).ravel()
        signal = df.iloc[:, 1].to_numpy(dtype=float).ravel()

        if time.size != signal.size:
            raise ValueError("Time and signal columns must have same length")

        return time, signal

    except Exception as e:
        raise RuntimeError(f"read_signalData_csv failed: {e}") from e


