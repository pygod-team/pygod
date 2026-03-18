# -*- coding: utf-8 -*-
"""
Metrics used to evaluate the outlier detection performance
"""
# Author: Yingtong Dou <ytongdou@gmail.com>, Kay Liu <zliu234@uic.edu>
# License: BSD 2 clause

import warnings

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score
)


def eval_roc_auc(label, score):
    """
    ROC-AUC score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.

    Returns
    -------
    roc_auc : float
        Average ROC-AUC score across different labels.
    """
    unique_labels = label.unique()
    if len(unique_labels) < 2:
        warnings.warn(
            "Only one class is present in y_true. ROC AUC score is "
            "not defined in that case. Returning 0.0.",
            UserWarning
        )
        return 0.0

    roc_auc = roc_auc_score(y_true=label, y_score=score)
    return roc_auc


def eval_recall_at_k(label, score, k=None):
    """
    Recall score for top k instances with the highest outlier scores.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.
    k : int, optional
        The number of instances to evaluate. ``None`` for
        recall. Default: ``None``.

    Returns
    -------
    recall_at_k : float
        Recall for top k instances with the highest outlier scores.
    """
    num_labels = int(sum(label))

    if num_labels == 0:
        warnings.warn(
            "No positive labels found in y_true. Returning 0.0.",
            UserWarning
        )
        return 0.0

    if k is None:
        k = num_labels

    # Validate k parameter
    if not isinstance(k, int):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")

    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    # Clamp k to valid range
    k = min(k, len(label))

    recall_at_k = sum(label[score.topk(k).indices]) / num_labels
    return recall_at_k


def eval_precision_at_k(label, score, k=None):
    """
    Precision score for top k instances with the highest outlier scores.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.
    k : int, optional
        The number of instances to evaluate. ``None`` for
        precision. Default: ``None``.

    Returns
    -------
    precision_at_k : float
        Precision for top k instances with the highest outlier scores.
    """
    if k is None:
        k = int(sum(label))

    # Validate k parameter
    if not isinstance(k, int):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")

    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    if k == 0:
        warnings.warn(
            "k is 0, which results in division by zero. Returning 0.0.",
            UserWarning
        )
        return 0.0

    # Clamp k to valid range
    k = min(k, len(label))

    precision_at_k = sum(label[score.topk(k).indices]) / k
    return precision_at_k


def eval_average_precision(label, score):
    """
    Average precision score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.

    Returns
    -------
    ap : float
        Average precision score.
    """

    ap = average_precision_score(y_true=label, y_score=score)
    return ap


def eval_f1(label, pred):
    """
    F1 score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    pred : torch.Tensor
        Outlier prediction in shape of ``(N, )``.

    Returns
    -------
    f1 : float
        F1 score.
    """

    f1 = f1_score(y_true=label, y_pred=pred)
    return f1
