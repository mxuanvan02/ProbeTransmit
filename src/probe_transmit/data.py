"""Dataset loading utilities for public ProbeTransmit experiments.

Raw third-party datasets are not redistributed with this repository. Set
``PROBE_TRANSMIT_DATA_ROOT`` to a local directory containing the downloaded and
prepared data files required by the experiment script you want to run.
"""
from __future__ import annotations
from pathlib import Path
import os

import numpy as np
import pandas as pd

DEFAULT_DATA_ROOT = Path(os.environ.get("PROBE_TRANSMIT_DATA_ROOT", "data/raw"))


def load_numeric_panel(csv_path: Path | str | None = None, *, label: str = "probe transmit") -> np.ndarray:
    csv_path = Path(csv_path) if csv_path else DEFAULT_DATA_ROOT / "Full Data Set.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. "
            "Set PROBE_TRANSMIT_DATA_ROOT to the directory containing 'Full Data Set.csv'."
        )
    raw = pd.read_csv(csv_path)
    # Keep numeric temperature streams for threshold-monitoring experiments.
    candidate_cols = [c for c in raw.columns if "Temperature" in c]
    if not candidate_cols:
        raise ValueError(f"No temperature columns found in {csv_path}: {list(raw.columns)}")
    sub = raw[candidate_cols].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    dropped = len(raw) - len(sub)
    print(
        f"[{label}] Loaded {len(sub)} rows, {len(candidate_cols)} columns from {csv_path} "
        f"(dropped {dropped} non-numeric rows)."
    )
    return sub.to_numpy(dtype=float)


def expand_virtual_loops(
    data: np.ndarray,
    target_n: int,
    seed: int = 1337,
    split_boundaries: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Construct virtual loops for hard scheduling stress.

    These are not new real sensors. They are deterministic transformations of the
    real columns to create an N-loop scheduling stress test. When
    ``split_boundaries`` (e.g., ``(2000, 6000)``) is provided, circular phase
    shifts are applied strictly within each chronological split so future test
    or validation samples can never leak into earlier segments.
    """
    if target_n <= data.shape[1]:
        return data[:, :target_n]
    T = data.shape[0]
    if split_boundaries:
        cuts = sorted({c for c in split_boundaries if 0 < c < T})
        segments = list(zip([0] + cuts, cuts + [T]))
    else:
        segments = [(0, T)]
    rng = np.random.default_rng(seed)
    cols = []
    t_full = np.arange(T)
    for j in range(target_n):
        base = data[:, j % data.shape[1]]
        x = np.empty(T, dtype=float)
        for s0, s1 in segments:
            seg = base[s0:s1]
            seg_len = len(seg)
            shift = (j * 97) % max(seg_len, 1)
            x[s0:s1] = np.roll(seg, shift).astype(float)
        x = x + 0.35 * np.sin(2 * np.pi * (t_full + 17 * j) / (12 * 24))
        x = x + rng.normal(0.0, 0.08 + 0.01 * (j % 5), size=T)
        cols.append(x)
    return np.column_stack(cols)


def select_starts(total_steps: int, window: int, n_windows: int) -> list[int]:
    if total_steps < window + n_windows:
        raise ValueError("Not enough data for the requested windows.")
    rng = np.random.default_rng(2026)
    starts = sorted(int(s) for s in rng.choice(total_steps - window - 1, size=n_windows, replace=False))
    return starts


def select_heldout_starts(
    total_steps: int,
    start_min: int,
    window: int,
    n_windows: int,
    seed: int = 2026,
) -> list[int]:
    """Select paired evaluation window starts strictly at or after ``start_min``."""
    max_start = total_steps - window - 1
    if max_start <= start_min:
        raise ValueError(f"Insufficient held-out length: start_min={start_min}, max_start={max_start}")
    pool = np.arange(start_min, max_start + 1)
    if len(pool) < n_windows:
        raise ValueError(f"Requested {n_windows} windows from pool size {len(pool)}")
    rng = np.random.default_rng(seed)
    starts = sorted(int(s) for s in rng.choice(pool, size=n_windows, replace=False))
    return starts


def select_nonoverlapping_heldout_starts(
    total_steps: int,
    start_min: int,
    window: int,
    n_windows: int,
) -> list[int]:
    """Select strictly non-overlapping windows of length ``window`` in [start_min, total_steps)."""
    avail = total_steps - start_min
    stride = avail // n_windows
    if stride < window:
        raise ValueError(
            f"Cannot fit {n_windows} non-overlapping windows of len {window} in [{start_min}, {total_steps})"
        )
    return [int(start_min + i * stride) for i in range(n_windows)]


def select_spaced_heldout_starts(
    total_steps: int,
    start_min: int,
    window: int,
    n_windows: int,
) -> list[int]:
    """Select evenly spaced deterministic window starts in [start_min, total_steps - window)."""
    max_start = total_steps - window - 1
    if max_start <= start_min:
        raise ValueError(f"Insufficient length: start_min={start_min}, max_start={max_start}")
    return [int(round(s)) for s in np.linspace(start_min, max_start, n_windows)]
