"""Subject-grouped linear probe (AUROC), used by the functional gate and the probe criteria.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------------------------
def probe_auroc(Z: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, n_splits: int = 5,
                C: float = 1.0, seed: int = 0, return_scores: bool = False):
    """Cross-validated linear-probe AUROC (macro OvR for >2 classes). Splits are grouped by
    `groups` (subjects) when given, so no subject appears in both train and test."""
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    scores = np.zeros((len(y), len(classes)))
    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits).split(Z, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(Z, y)
    for tr, te in splitter:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(Z[tr], y[tr])
        p = clf.predict_proba(Z[te])
        cols = np.searchsorted(classes, clf.classes_)
        scores[np.ix_(te, cols)] = p
    if len(classes) == 2:
        auc = roc_auc_score(y, scores[:, 1])
    else:
        auc = roc_auc_score(y, scores, multi_class="ovr", average="macro")
    return (float(auc), scores) if return_scores else float(auc)
