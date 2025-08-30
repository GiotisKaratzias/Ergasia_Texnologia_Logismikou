from __future__ import annotations

from typing import Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

POSSIBLE_TARGET_NAMES: List[str] = [
    "target", "label", "labels", "y", "class", "status", "phenotype", "case_control",
    "outcome", "response"
]

def to_pandas(X, y=None) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    if y is None:
        return X, None
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y πρέπει να είναι 1-D (Series) ή DataFrame μίας στήλης.")
        y = y.iloc[:, 0]
    elif not isinstance(y, pd.Series):
        y = pd.Series(y)
    return X, y

def align_xy(
    X: pd.DataFrame,
    y: pd.Series,
    drop_nan_in_y: bool = True,
    allow_positional_truncate: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    if X is None or y is None:
        raise ValueError("align_xy: X ή/και y είναι None.")
    if drop_nan_in_y:
        y = y[~y.isna()]
    if len(X) == len(y) and X.index.equals(y.index):
        return X, y
    common_idx = X.index.intersection(y.index)
    if len(common_idx) > 0:
        X2 = X.loc[common_idx].copy()
        y2 = y.loc[common_idx].copy()
        return X2, y2
    if allow_positional_truncate:
        m = min(len(X), len(y))
        return X.iloc[:m].copy(), y.iloc[:m].copy()
    raise ValueError("align_xy: Δεν βρέθηκε κοινός index και δεν επιτρέπεται positional truncation.")

def ensure_numeric(X: pd.DataFrame, coerce: bool = True) -> pd.DataFrame:
    X = X.copy()
    if coerce:
        for c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.select_dtypes(include=[np.number])
    return X

def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    lower_cols = {c.lower(): c for c in df.columns}
    for guess in POSSIBLE_TARGET_NAMES:
        if guess in lower_cols:
            return lower_cols[guess]
    return None

def prepare_features(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    keep = [c for c in df.columns if c not in exclude]
    X = df[keep]
    X = ensure_numeric(X, coerce=True)
    X = X.dropna(axis=0, how="all")
    return X

def impute_missing(
    X: pd.DataFrame,
    strategy: str = "median",
    fill_value: float | int | str | None = None
) -> pd.DataFrame:
    """
    Αντικατάσταση NaN στα features με SimpleImputer.
    strategy: 'mean' | 'median' | 'most_frequent' | 'constant'
    """
    imp = SimpleImputer(strategy=strategy, fill_value=fill_value)
    Xt = imp.fit_transform(X)
    return pd.DataFrame(Xt, columns=X.columns, index=X.index)