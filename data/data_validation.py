"""OHLCV validation and cleaning. Pure pandas/numpy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


class DataValidationError(ValueError):
    pass


@dataclass
class ValidationReport:
    issues: List[str] = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0
    duplicates_removed: int = 0
    rows_filled: int = 0
    rows_dropped: int = 0

    def add(self, msg: str) -> None:
        self.issues.append(msg)

    def summary(self) -> str:
        if not self.issues:
            return f"OK ({self.rows_out} rows)"
        return "; ".join(self.issues)


def validate_and_clean(
    df: pd.DataFrame,
    min_rows: int = 60,
    max_ffill: int = 3,
    outlier_return: float = 0.5,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Return a cleaned OHLCV frame (DatetimeIndex, sorted, unique) and a report.

    Steps: normalise columns/index -> drop duplicate timestamps -> coerce numerics ->
    forward-fill short gaps (<= max_ffill) -> drop remaining NaN/non-positive rows ->
    repair inconsistent High/Low -> flag (not remove) extreme one-bar moves.
    """
    rep = ValidationReport(rows_in=0 if df is None else len(df))
    if df is None or len(df) == 0:
        raise DataValidationError("empty dataframe")

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    # Case-insensitive column match
    lower = {c.lower(): c for c in out.columns}
    rename = {}
    for col in REQUIRED:
        if col in out.columns:
            continue
        if col.lower() in lower:
            rename[lower[col.lower()]] = col
    out = out.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in out.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    out = out[REQUIRED]

    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index)
        except Exception as exc:  # pragma: no cover - defensive
            raise DataValidationError(f"index is not datetime-like: {exc}") from exc
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index.name = "Date"

    out = out[~out.index.isna()]
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
        rep.add("index was not sorted; sorted ascending")

    dup = int(out.index.duplicated(keep="last").sum())
    if dup:
        out = out[~out.index.duplicated(keep="last")]
        rep.duplicates_removed = dup
        rep.add(f"removed {dup} duplicate timestamps")

    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    # non-positive prices are invalid; volume can be zero
    for col in ["Open", "High", "Low", "Close"]:
        bad = out[col] <= 0
        if bad.any():
            out.loc[bad, col] = np.nan

    n_nan_before = int(out[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum())
    if n_nan_before:
        filled = out.ffill(limit=max_ffill)
        rep.rows_filled = n_nan_before - int(filled[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum())
        out = filled
        if rep.rows_filled:
            rep.add(f"forward-filled {rep.rows_filled} rows (limit {max_ffill})")
    before = len(out)
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    rep.rows_dropped = before - len(out)
    if rep.rows_dropped:
        rep.add(f"dropped {rep.rows_dropped} rows with unrecoverable missing prices")

    # OHLC consistency: High must be max, Low must be min of the bar
    hi = out[["Open", "High", "Low", "Close"]].max(axis=1)
    lo = out[["Open", "High", "Low", "Close"]].min(axis=1)
    fixed = int(((out["High"] < hi) | (out["Low"] > lo)).sum())
    if fixed:
        out["High"], out["Low"] = hi, lo
        rep.add(f"repaired {fixed} bars with inconsistent High/Low")

    rets = out["Close"].pct_change().abs()
    n_out = int((rets > outlier_return).sum())
    if n_out:
        rep.add(f"warning: {n_out} bars with |return| > {outlier_return:.0%} (kept; check splits/errors)")

    rep.rows_out = len(out)
    if len(out) < min_rows:
        raise DataValidationError(f"only {len(out)} valid rows after cleaning (need >= {min_rows})")
    return out, rep
