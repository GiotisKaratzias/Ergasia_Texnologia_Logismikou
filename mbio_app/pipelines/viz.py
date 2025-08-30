from __future__ import annotations

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

def plot_confusion_matrix(cm: np.ndarray, class_names: Optional[list] = None, title: str = "Confusion Matrix"):
    if cm is None:
        st.info("Δεν υπάρχει διαθέσιμο confusion matrix.")
        return
    fig, ax = plt.subplots()
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if class_names is not None:
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels([str(c) for c in class_names], rotation=45, ha="right")
        ax.set_yticklabels([str(c) for c in class_names])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    st.pyplot(fig)

def plot_roc_curve(y_true_bin: np.ndarray, scores: np.ndarray, title: str = "ROC Curve"):
    try:
        from sklearn.metrics import roc_curve, auc
    except Exception:
        st.warning("Δεν βρέθηκε scikit-learn για ROC.")
        return
    fpr, tpr, _ = roc_curve(y_true_bin, scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    st.pyplot(fig)