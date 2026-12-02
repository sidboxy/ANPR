"""Minimal markdown helpers for generated reports (no extra dependencies)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _fmt(value: Any, float_digits: int) -> str:
    if isinstance(value, float):
        if value != value:  # NaN
            return "-"
        if value.is_integer() and abs(value) >= 1:
            return f"{int(value):,}"
        return f"{value:.{float_digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value).replace("|", "\\|")


def df_to_markdown(df: pd.DataFrame, float_digits: int = 3, index: bool = True) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        cells = ([_fmt(idx, float_digits)] if index else []) + [
            _fmt(v.item() if hasattr(v, "item") else v, float_digits) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(value: float, digits: int = 1) -> str:
    """Format a fraction as a percentage string."""
    return f"{value * 100:.{digits}f}%"
