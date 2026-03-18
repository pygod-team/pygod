# -*- coding: utf-8 -*-
import unittest
import warnings
from numpy.testing import assert_allclose

import torch
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import f1_score

from pygod.metric import eval_roc_auc
from pygod.metric import eval_recall_at_k
from pygod.metric import eval_precision_at_k
from pygod.metric import eval_average_precision
from pygod.metric import eval_f1


class TestMetric(unittest.TestCase):

    def setUp(self):
        self.y = torch.tensor([0, 0, 1, 1, 1, 0, 0, 0, 1])
        self.score = torch.tensor([0.1, 0.2, 0.2, 0.8, 0.2, 0.5, 0.7, 0.9, 1.])
        self.pred = torch.tensor([0, 0, 0, 1, 0, 0, 1, 1, 1])

    def test_eval_roc_auc(self):
        assert_allclose(roc_auc_score(self.y, self.score),
                        eval_roc_auc(self.y, self.score))

    def test_eval_recall_at_k(self):
        assert_allclose(recall_score(self.y, self.pred),
                        eval_recall_at_k(self.y, self.score))
        assert_allclose(recall_score(self.y, self.pred),
                        eval_recall_at_k(self.y, self.score, k=4))

    def test_eval_precision_at_k(self):
        assert_allclose(precision_score(self.y, self.pred),
                        eval_precision_at_k(self.y, self.score))
        assert_allclose(precision_score(self.y, self.pred),
                        eval_precision_at_k(self.y, self.score, k=4))

    def test_eval_average_precision(self):
        assert_allclose(average_precision_score(self.y, self.score),
                        eval_average_precision(self.y, self.score))

    def test_eval_f1(self):
        assert_allclose(f1_score(self.y, self.pred),
                        eval_f1(self.y, self.pred))


class TestMetricEdgeCases(unittest.TestCase):
    """Tests for edge cases and boundary conditions in metric functions."""

    def setUp(self):
        self.y_all_zeros = torch.tensor([0, 0, 0, 0, 0])
        self.y_all_ones = torch.tensor([1, 1, 1, 1, 1])
        self.y_mixed = torch.tensor([0, 0, 1, 1])
        self.score = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
        self.score_mixed = torch.tensor([0.1, 0.2, 0.3, 0.4])

    # --- eval_roc_auc edge cases ---

    def test_eval_roc_auc_all_zeros(self):
        """eval_roc_auc should return 0.0 with a warning when all labels are 0."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = eval_roc_auc(self.y_all_zeros, self.score)
            self.assertEqual(result, 0.0)
            self.assertEqual(len(w), 1)
            self.assertIn("Only one class", str(w[0].message))

    def test_eval_roc_auc_all_ones(self):
        """eval_roc_auc should return 0.0 with a warning when all labels are 1."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = eval_roc_auc(self.y_all_ones, self.score)
            self.assertEqual(result, 0.0)
            self.assertEqual(len(w), 1)
            self.assertIn("Only one class", str(w[0].message))

    # --- eval_recall_at_k edge cases ---

    def test_eval_recall_at_k_no_positives(self):
        """eval_recall_at_k should return 0.0 with a warning when no positive labels."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = eval_recall_at_k(self.y_all_zeros, self.score)
            self.assertEqual(result, 0.0)
            self.assertEqual(len(w), 1)
            self.assertIn("No positive labels", str(w[0].message))

    def test_eval_recall_at_k_zero_k(self):
        """eval_recall_at_k should return 0.0 when k=0."""
        result = eval_recall_at_k(self.y_mixed, self.score_mixed, k=0)
        self.assertEqual(result, 0.0)

    def test_eval_recall_at_k_large_k(self):
        """eval_recall_at_k should clamp k to len(label) when k > len(label)."""
        result = eval_recall_at_k(self.y_mixed, self.score_mixed, k=100)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_eval_recall_at_k_negative_k(self):
        """eval_recall_at_k should raise ValueError for negative k."""
        with self.assertRaises(ValueError):
            eval_recall_at_k(self.y_mixed, self.score_mixed, k=-1)

    def test_eval_recall_at_k_float_k(self):
        """eval_recall_at_k should raise TypeError for float k."""
        with self.assertRaises(TypeError):
            eval_recall_at_k(self.y_mixed, self.score_mixed, k=2.5)

    # --- eval_precision_at_k edge cases ---

    def test_eval_precision_at_k_zero_k(self):
        """eval_precision_at_k should return 0.0 with a warning when k=0."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = eval_precision_at_k(self.y_mixed, self.score_mixed, k=0)
            self.assertEqual(result, 0.0)
            self.assertEqual(len(w), 1)
            self.assertIn("division by zero", str(w[0].message))

    def test_eval_precision_at_k_large_k(self):
        """eval_precision_at_k should clamp k to len(label) when k > len(label)."""
        result = eval_precision_at_k(self.y_mixed, self.score_mixed, k=100)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_eval_precision_at_k_negative_k(self):
        """eval_precision_at_k should raise ValueError for negative k."""
        with self.assertRaises(ValueError):
            eval_precision_at_k(self.y_mixed, self.score_mixed, k=-1)

    def test_eval_precision_at_k_float_k(self):
        """eval_precision_at_k should raise TypeError for float k."""
        with self.assertRaises(TypeError):
            eval_precision_at_k(self.y_mixed, self.score_mixed, k=2.5)
