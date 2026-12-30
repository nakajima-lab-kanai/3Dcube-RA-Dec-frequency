"""雑音の見積もり・輝線の検出(line_detection.py)と、LO 周波数で変わる利得(noise.fm_gain)のテスト"""
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import iterative, line_detection as L, noise, pipeline
from fmlo_sim.config import FmGainConfig, config_from_dict, read_yaml
from fmlo_sim.cube import FrequencyGrid

ROOT = Path(__file__).resolve().parents[1]
N = 2048


def spectrum(seed=0, peak=0.0, fwhm=512.0, bowl=0.0):
    x = np.arange(N) - N / 2
    g = np.exp(-4 * np.log(2) * (x / fwhm) ** 2)
    return np.random.default_rng(seed).normal(0, 1, N) + peak * g - bowl * np.exp(-4 * np.log(2) * (x / 1500) ** 2)


def hits(n=600):
    return np.full(N, n)


@pytest.mark.parametrize("method", L.NOISE_ESTIMATORS)
def test_noise_only_estimate_is_unbiased(method):
    r = [L.estimate_sigma0(spectrum(i), hits(), 600, method) for i in range(20)]
    assert np.mean(r) == pytest.approx(1.0, abs=0.03)


def test_difference_estimator_ignores_a_broad_bright_line():
    s = spectrum(1, peak=100.0, bowl=30.0)
    assert L.estimate_sigma0(s, hits(), 600, "diff") == pytest.approx(1.0, abs=0.1)
    assert L.estimate_sigma0(s, hits(), 600, "mad") > 5.0


def test_default_model_equals_the_original_one():
    s = spectrum(2, peak=20.0, fwhm=30.0)
    a = iterative.make_noise_free_model(s, hits(), 600, 5.0)[0]
    np.testing.assert_allclose(L.line_model(s, hits(), 600, 5.0)[0], a, atol=1e-12)


def test_binning_finds_a_weak_broad_line_without_false_lines():
    weak = [np.count_nonzero(L.line_model(spectrum(i, peak=1.5), hits(), 600, 5.0, "diff", w, True)[0])
            for i in range(10) for w in ((1,), (1, 4, 16, 64))]
    assert np.mean(weak[0::2]) < 2 and min(weak[1::2]) > 100
    false = [np.count_nonzero(L.line_model(spectrum(i), hits(), 600, 5.0, "diff", (1, 4, 16, 64), True)[0]) for i in range(40)]
    assert np.count_nonzero(false) <= 1


def test_positive_only_and_peak_fraction():
    s = spectrum(3, peak=100.0, fwhm=100.0, bowl=30.0)
    both = L.line_model(s, hits(), 600, 5.0, "diff")[0]
    pos = L.line_model(s, hits(), 600, 5.0, "diff", (1,), True)[0]
    top = L.line_model(s, hits(), 600, 5.0, "diff", (1,), True, 0.5)[0]
    assert (both < 0).any() and not (pos < 0).any()
    assert 0 < np.count_nonzero(top) < np.count_nonzero(pos) and top[top > 0].min() > 0.49 * s.max()


def test_fm_gain_shape_and_default_off():
    grid = FrequencyGrid(np.zeros(20), 8, 6, 1e-3, 150.0)
    sh = np.array([0, 125, 250])
    lo = noise.fm_gain(FmGainConfig(), grid, sh)
    np.testing.assert_allclose(lo, np.array([0.1, -0.1, 0.1])[:, None] * np.ones(8), atol=1e-12)
    rf = noise.fm_gain(FmGainConfig(if_coupling=1.0), grid, np.array([0, 1]))
    np.testing.assert_allclose(rf[0, 1:], rf[1, :-1])                # 空の周波数に固定:1 ch ずらすと同じ値
    x = np.full((3, 8), 2.0)
    np.testing.assert_allclose(noise.fm_gain_tod(FmGainConfig(), grid, sh, x), lo * 402.0)
    data = read_yaml(ROOT / "config" / "default.yaml")
    assert not config_from_dict(data).noise.fm_gain.enabled


def test_fm_gain_is_recorded_as_a_noise_component():
    data = read_yaml(ROOT / "config" / "default.yaml")
    over = {"spectrometer.n_channels": 256, "modulation.half_width_ch": 50, "observation.duration_s": 5.0}
    a = pipeline.simulate(config_from_dict(data, over))
    b = pipeline.simulate(config_from_dict(data, {**over, "noise.fm_gain.enabled": True}))
    extra = b.noise.components["fm_gain"]
    assert "fm_gain" not in a.noise.components
    np.testing.assert_allclose(b.observed, a.observed + extra)
    np.testing.assert_allclose(extra, noise.fm_gain(b.cfg.noise.fm_gain, b.grid, b.shifts_ch) * (a.observed + 400.0))


@pytest.mark.parametrize("over", [{"removal.noise_estimator": "std"}, {"removal.detect_smooth_ch": [0]},
                                  {"removal.detect_peak_fraction": 1.0}, {"noise.fm_gain.period_mhz": 0.0}])
def test_invalid_settings(over):
    with pytest.raises(ValueError):
        config_from_dict(read_yaml(ROOT / "config" / "default.yaml"), over)
