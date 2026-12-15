"""Summaries of paired out-of-sample errors."""
import pandas as pd

def paired_rmse_reduction(traditional: pd.Series, combined: pd.Series) -> pd.Series:
    """Percentage reduction; positive values favor the combined model."""
    if not traditional.index.equals(combined.index) or (traditional <= 0).any():
        raise ValueError("Aligned observations and positive traditional RMSE required")
    return 100 * (traditional - combined) / traditional
