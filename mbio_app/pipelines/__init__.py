from .ml import (
    train_classifier,
    run_kmeans,
    run_agglomerative,
)
from .preprocessing import (
    to_pandas,
    align_xy,
    ensure_numeric,
    infer_target_column,
    prepare_features,
    impute_missing,  # <-- export του imputer
)
from .viz import (
    plot_confusion_matrix,
    plot_roc_curve,
)
from .datasets import make_demo_expression