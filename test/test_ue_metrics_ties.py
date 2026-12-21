from itertools import permutations

import numpy as np
import pytest

from lm_polygraph.ue_metrics.pred_rej_area import PredictionRejectionArea
from lm_polygraph.ue_metrics.risk_cov_curve import RiskCoverageCurveAUC

TARGET = [1.0] * 5 + [0.0] * 5


@pytest.mark.parametrize("metric", [PredictionRejectionArea(), RiskCoverageCurveAUC()])
def test_tied_estimates_do_not_depend_on_input_order(metric):
    # A constant estimator carries no information, so reordering the rows must
    # not change its score.
    constant = [0.5] * len(TARGET)
    assert metric(constant, TARGET) == pytest.approx(metric(constant, TARGET[::-1]))


@pytest.mark.parametrize("metric", [PredictionRejectionArea(), RiskCoverageCurveAUC()])
def test_tied_block_scores_as_its_mean(metric):
    # Ties are scored as the average over all orders inside the tied block.
    estimator = [0.0, 1.0, 1.0, 1.0, 2.0]
    target = [1.0, 1.0, 0.0, 0.0, 0.0]
    middle = target[1:4]
    expected = np.mean(
        [
            metric(estimator, [target[0], *order, target[4]])
            for order in permutations(middle)
        ]
    )
    assert metric(estimator, target) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [PredictionRejectionArea(), RiskCoverageCurveAUC()])
def test_distinct_estimates_are_unchanged(metric):
    rng = np.random.default_rng(1)
    estimator = rng.normal(size=50)
    target = rng.uniform(size=50)
    order = np.argsort(estimator)
    # Reference: the curve built from a plain sort, which is unambiguous without ties.
    if isinstance(metric, PredictionRejectionArea):
        t = (target - target.min()) / (target.max() - target.min())
        cumsum = np.cumsum(t[order])
        reference = np.sum((cumsum / np.arange(1, 51))[::-1]) / 50
    else:
        t = (target - target.min()) / (target.max() - target.min())
        reference = (np.cumsum((1 - t)[order]) / np.arange(1, 51)).mean()
    assert metric(estimator, target) == pytest.approx(reference)
