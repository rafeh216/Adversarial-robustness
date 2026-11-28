"""
CSV logger – append one row per epoch to a flat CSV file.

Columns: experiment, model, seed, epoch, train_loss, train_acc,
         val_loss, val_acc, lr, time_s
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


_FIELDNAMES: Sequence[str] = (
    "experiment",
    "model",
    "seed",
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "time_s",
)


class CSVLogger:
    """Append-only CSV logger for experiment tracking.

    Parameters
    ----------
    log_dir  : str | Path – directory where the CSV file is stored.
    filename : str        – CSV file name (default ``"metrics.csv"``).
    """

    def __init__(
        self,
        log_dir: str | Path = "results",
        filename: str = "metrics.csv",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / filename
        self._ensure_header()

    # ----------------------------------------------------------------
    def _ensure_header(self) -> None:
        """Write the CSV header if the file does not exist yet."""
        if not self.path.exists():
            with open(self.path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
                writer.writeheader()

    # ----------------------------------------------------------------
    def log(self, row: Dict[str, Any]) -> None:
        """Append a single row (dict whose keys <= _FIELDNAMES)."""
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
            writer.writerow({k: row.get(k, "") for k in _FIELDNAMES})

    # ----------------------------------------------------------------
    def __repr__(self) -> str:
        return f"CSVLogger(path={self.path})"
