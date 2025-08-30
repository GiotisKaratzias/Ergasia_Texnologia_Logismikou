from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, AgglomerativeClustering

from .preprocessing import to_pandas, align_xy, ensure_numeric

@dataclass
class EvalPack:
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray]
    labels_: np.ndarray
    pos_label: Any
    clf_name: str
    params: Dict[str, Any]
    conf_mat: Optional[np.ndarray] = None

def _resolve_pos_label(y_like: np.ndarray) -> Any:
    uniques = np.unique(y_like)
    if "case" in uniques:
        return "case"
    if 1 in uniques:
        return 1
    return np.sort(uniques)[0]

def _classifier_factory(clf_name: str, params: Dict[str, Any]):
    name = (clf_name or "").strip().lower()
    if name in {"logreg", "logistic", "logisticregression"}:
        return LogisticRegression(max_iter=1000, **params)
    if name in {"rf", "randomforest", "randomforestclassifier"}:
        return RandomForestClassifier(
            n_estimators=params.pop("n_estimators", 300),
            random_state=params.pop("random_state", None),
            n_jobs=params.pop("n_jobs", -1),
            **params,
        )
    if name in {"gb", "gboost", "gradientboosting", "gradientboostingclassifier"}:
        return GradientBoostingClassifier(**params)
    if name in {"svc", "svm"}:
        probability = params.pop("probability", True)
        return SVC(probability=probability, **params)
    if name in {"hgb", "histgb", "histgradientboosting"}:
        # δέχεται NaN εγγενώς
        return HistGradientBoostingClassifier(**params)
    # default
    return LogisticRegression(max_iter=1000, **params)

def _get_proba_or_score(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)
        return scores
    return None

def _binarize_y(y_true: np.ndarray, pos_label: Any) -> np.ndarray:
    return (y_true == pos_label).astype(int)

def train_classifier(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    clf_name: str,
    params: Dict[str, Any],
    test_size: float = 0.2,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[Any, Dict[str, Any], EvalPack]:

    X, y = to_pandas(X, y)
    X = ensure_numeric(X, coerce=True)
    X = X.dropna(axis=0, how="all")
    X, y = align_xy(X, y, drop_nan_in_y=True, allow_positional_truncate=True)

    if len(X) != len(y):
        raise ValueError(f"X και y έχουν διαφορετικά μήκη μετά την ευθυγράμμιση: {len(X)} vs {len(y)}")
    if len(X) == 0:
        raise ValueError("Μετά την ευθυγράμμιση δεν έμειναν δείγματα.")

    X_np = X.values
    y_np = y.values

    stratify_arg = y_np if stratify and len(np.unique(y_np)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_np, y_np,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_arg,
    )

    clf = _classifier_factory(clf_name, params.copy())
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    pos_label = _resolve_pos_label(y_test)

    metrics: Dict[str, Any] = {}
    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred,
        average="binary",
        pos_label=pos_label,
        zero_division=0,
    )
    metrics["precision"] = float(prec)
    metrics["recall"] = float(rec)
    metrics["f1"] = float(f1)

    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_pred,
        average="macro",
        zero_division=0,
    )
    metrics["precision_macro"] = float(prec_m)
    metrics["recall_macro"] = float(rec_m)
    metrics["f1_macro"] = float(f1_m)

    try:
        cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))
    except Exception:
        cm = None

    proba_or_score = _get_proba_or_score(clf, X_test)
    roc_auc: Optional[float] = None
    unique_test = np.unique(y_test)
    if len(unique_test) == 2 and proba_or_score is not None:
        try:
            if hasattr(clf, "predict_proba"):
                classes_ = clf.classes_
                if pos_label in classes_:
                    pos_idx = int(np.where(classes_ == pos_label)[0][0])
                else:
                    pos_idx = 1 if proba_or_score.shape[1] > 1 else 0
                pos_scores = proba_or_score[:, pos_idx] if proba_or_score.ndim == 2 else proba_or_score
            else:
                if proba_or_score.ndim == 2 and proba_or_score.shape[1] > 1:
                    classes_ = getattr(clf, "classes_", unique_test)
                    if pos_label in classes_:
                        pos_idx = int(np.where(classes_ == pos_label)[0][0])
                    else:
                        pos_idx = 1 if proba_or_score.shape[1] > 1 else 0
                    pos_scores = proba_or_score[:, pos_idx]
                else:
                    pos_scores = proba_or_score.ravel()

            y_true_bin = _binarize_y(y_test, pos_label)
            roc_auc = float(roc_auc_score(y_true_bin, pos_scores))
        except Exception:
            roc_auc = None

    metrics["roc_auc"] = roc_auc

    y_proba_for_pos = None
    if proba_or_score is not None:
        if hasattr(clf, "predict_proba"):
            try:
                classes_ = clf.classes_
                if pos_label in classes_:
                    pos_idx = int(np.where(classes_ == pos_label)[0][0])
                else:
                    pos_idx = 1 if proba_or_score.shape[1] > 1 else 0
                y_proba_for_pos = proba_or_score[:, pos_idx].reshape(-1, 1)
            except Exception:
                y_proba_for_pos = proba_or_score
        else:
            y_proba_for_pos = proba_or_score

    eval_pack = EvalPack(
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba_for_pos,
        labels_=unique_test,
        pos_label=pos_label,
        clf_name=clf_name,
        params=params,
        conf_mat=cm,
    )

    return clf, metrics, eval_pack

def run_kmeans(X, n_clusters: int = 2, random_state: int = 42):
    Xdf, _ = to_pandas(X, None)
    Xdf = ensure_numeric(Xdf, coerce=True)
    Xdf = Xdf.dropna(axis=0, how="all")
    model = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = model.fit_predict(Xdf.values)
    # Μετατροπή labels σε Python int για ασφαλές serialization
    labels = labels.astype(int)
    return model, labels

def run_agglomerative(X, n_clusters: int = 2, linkage: str = "ward"):
    Xdf, _ = to_pandas(X, None)
    Xdf = ensure_numeric(Xdf, coerce=True)
    Xdf = Xdf.dropna(axis=0, how="all")
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(Xdf.values)
    # Μετατροπή labels σε Python int για ασφαλές serialization
    labels = labels.astype(int)
    return model, labels