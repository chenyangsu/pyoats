import numpy as np
import pytest
from scipy.stats import genpareto

from oats.models.predictive.fluxev import _SPOTMoM
from oats.threshold import *
from oats.threshold.spot import _GPDThreshold

THRES = [QuantileThreshold, POTThreshold, SPOTThreshold, JenksThreshold]


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_1d(test_sv_1d, thres):
    t = thres()
    t.fit(test_sv_1d)
    threshold = t.get_threshold(test_sv_1d)

    assert threshold.shape == (200,)


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_2d(test_sv_2d, thres):
    t = thres()
    t.fit(test_sv_2d)
    threshold = t.get_threshold(test_sv_2d)

    assert threshold.shape == (200,)


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_mv(test_mv, thres):
    t = thres()
    t.fit(test_mv)
    threshold = t.get_threshold(test_mv)

    assert threshold.shape == (200, 2)


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_1d_untrained(test_sv_1d, thres):
    t = thres()
    threshold = t.get_threshold(test_sv_1d)

    assert threshold.shape == (200,)


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_2d_untrained(test_sv_2d, thres):
    t = thres()
    threshold = t.get_threshold(test_sv_2d)

    assert threshold.shape == (200,)


@pytest.mark.threshold
@pytest.mark.parametrize("thres", THRES)
def test_threshold_univariate_mv_untrained(test_mv, thres):
    t = thres()
    threshold = t.get_threshold(test_mv)

    assert threshold.shape == (200, 2)


@pytest.mark.threshold
def test_gpd_mle_parameter_order_and_pot_threshold():
    rng = np.random.default_rng(42)
    data = rng.pareto(a=3.0, size=5000)
    tail_level = 0.95
    q = 1e-4

    t = np.quantile(data, tail_level)
    peaks = data[data >= t] - t
    expected_gamma, _, expected_sigma = genpareto.fit(peaks, floc=0)

    for sigma, gamma in (
        POTThreshold._get_gpd_param(peaks),
        _GPDThreshold.get_gpd_params(peaks, estimator="MLE"),
        _SPOTMoM.get_gpd_params(peaks, mle=True),
    ):
        assert np.isclose(sigma, expected_sigma)
        assert np.isclose(gamma, expected_gamma)

    expected_threshold = t + genpareto.isf(
        q * len(data) / len(peaks), expected_gamma, loc=0, scale=expected_sigma
    )
    actual_threshold = POTThreshold().get_threshold(data, q=q, tail_level=tail_level)
    assert np.allclose(actual_threshold, expected_threshold)
