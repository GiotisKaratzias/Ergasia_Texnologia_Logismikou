from __future__ import annotations

import numpy as np
import pandas as pd

def make_demo_expression(n_samples: int = 200, n_genes: int = 1000, n_signal: int = 50, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n_samples, n_genes))
    y = rng.choice([0, 1], size=n_samples, p=[0.45, 0.55])
    signal = rng.normal(2.0, 0.5, size=(n_samples, n_signal))
    X[y == 1, :n_signal] += signal[y == 1]
    cols = [f"GENE_{i:04d}" for i in range(n_genes)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "target", y.astype(int))
    df.insert(0, "sample_id", [f"S{i:03d}" for i in range(n_samples)])
    return df
