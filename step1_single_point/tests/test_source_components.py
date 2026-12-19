"""複数成分の天体(案 B:Orion に似せた模型)と、領域ごとの評価・散布図の当てはめのテスト"""
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import cube as cube_mod
from fmlo_sim import evaluation
from fmlo_sim.config import SourceComponent, load_config
from fmlo_sim.units import C_KMS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
SIM = CONFIG_DIR / "simulator.yaml"
ORION = CONFIG_DIR / "step2_orion_like.yaml"
SMALL = {"cube.half_extent_arcsec": 60.0, "spectrometer.n_channels": 256}


def _component_dict(**kw):
    d = {"ra_arcsec": 0.0, "dec_arcsec": 0.0, "sigma_major_arcsec": 20.0, "peak_k": 3.0, "line_fwhm_kms": 50.0}
    d.update(kw)
    return d


def test_single_circular_component_matches_gaussian_source():
    """円形 1 成分は、従来の 1 つのガウシアン(sigma_arcsec・peak_k)と同じキューブになる"""
    base = load_config(SIM, {**SMALL, "source.sigma_arcsec": 20.0, "source.center_ra_arcsec": 8.0,
                             "source.center_dec_arcsec": -12.0})
    comp = load_config(SIM, {**SMALL, "source.components": [
        _component_dict(ra_arcsec=8.0, dec_arcsec=-12.0, peak_k=base.source.peak_k,
                        line_fwhm_kms=base.source.line_fwhm_kms)]})
    grid = cube_mod.make_frequency_grid(base)
    a, _, _ = cube_mod.make_gaussian_cube(base, grid)
    b, _, _ = cube_mod.make_gaussian_cube(comp, grid)
    assert np.allclose(a, b, atol=1e-6)


def test_ellipse_orientation_follows_position_angle():
    """pa = 0 は長軸が南北(Dec)、pa = 90 は東西(RA)"""
    ax = np.arange(-100.0, 101.0, 1.0)
    north = SourceComponent(0.0, 0.0, sigma_major_arcsec=40.0, sigma_minor_arcsec=10.0, peak_k=1.0,
                            line_fwhm_kms=5.0, pa_deg=0.0)
    m = cube_mod.elliptical_gaussian_map(ax, ax, north)
    i0 = 100
    assert m[i0, i0 + 40] == pytest.approx(np.exp(-0.5))   # Dec 方向に σ_major
    assert m[i0 + 10, i0] == pytest.approx(np.exp(-0.5))   # RA 方向に σ_minor
    east = SourceComponent(0.0, 0.0, sigma_major_arcsec=40.0, sigma_minor_arcsec=10.0, peak_k=1.0,
                           line_fwhm_kms=5.0, pa_deg=90.0)
    m = cube_mod.elliptical_gaussian_map(ax, ax, east)
    assert m[i0 + 40, i0] == pytest.approx(np.exp(-0.5))
    assert m[i0, i0 + 10] == pytest.approx(np.exp(-0.5))


def test_components_add_up_and_velocity_shifts_line():
    cfg2 = load_config(SIM, {**SMALL, "source.components": [
        _component_dict(ra_arcsec=-20.0, line_fwhm_kms=10.0), _component_dict(ra_arcsec=20.0, velocity_kms=30.0,
                                                                                line_fwhm_kms=10.0)]})
    grid = cube_mod.make_frequency_grid(cfg2)
    both, ra, dec = cube_mod.make_gaussian_cube(cfg2, grid)
    parts = [cube_mod.make_component_cube([c], cfg2.source.center_freq_ghz, ra, dec, grid.freq_ghz)
             for c in cfg2.source.components]
    assert np.allclose(both, parts[0] + parts[1], atol=1e-6)
    # 速度 +30 km/s の成分の輝線中心は ν0 (1 − v/c)
    spec = parts[1][np.argmin(np.abs(ra - 20.0)), np.argmin(np.abs(dec)), :]
    nu_peak = grid.freq_ghz[int(np.argmax(spec))]
    assert nu_peak == pytest.approx(cfg2.source.center_freq_ghz * (1 - 30.0 / C_KMS),
                                    abs=grid.channel_width_ghz)


def test_invalid_components_raise():
    with pytest.raises(ValueError):
        load_config(SIM, {"source.components": [_component_dict(sigma_major_arcsec=0.0)]})
    with pytest.raises(ValueError):
        load_config(SIM, {"source.components": [_component_dict(line_fwhm_kms=-1.0)]})
    with pytest.raises(ValueError):
        load_config(SIM, {"source.components": []})
    with pytest.raises(ValueError):
        load_config(SIM, {"source.components": [{"ra_arcsec": 0.0}]})        # 必須キーの不足
    with pytest.raises(ValueError):
        load_config(SIM, {"comparison.basket_width_kms": 0.0})


def test_orion_like_config_builds_ridge_and_cores():
    """Orion に似せた設定:尾根はマップの南北端まで残り、核の位置が積分強度の極大になる"""
    cfg = load_config(ORION, {"cube.half_extent_arcsec": 320.0, "cube.pixel_arcsec": 8.0,
                              "spectrometer.n_channels": 512})
    grid = cube_mod.make_frequency_grid(cfg)
    c, ra, dec = cube_mod.make_gaussian_cube(cfg, grid)
    mom = c.sum(axis=2)
    i_ridge = int(np.argmin(np.abs(ra + 80.0)))
    # 尾根は Dec ±300" でも中心付近の半分以上ある(マップの外まで延びる)
    j_edge = int(np.argmin(np.abs(dec - 296.0)))
    j_mid = int(np.argmin(np.abs(dec - 40.0)))
    assert mom[i_ridge, j_edge] > 0.5 * mom[i_ridge, j_mid]
    # 核 1 の位置が全体の最大
    i, j = np.unravel_index(int(np.argmax(mom)), mom.shape)
    assert abs(ra[i] + 80.0) <= 8.0 and abs(dec[j] - 100.0) <= 8.0
    # 尾根から東西に離れると天体はほぼ 0
    i_far = int(np.argmin(np.abs(ra - 200.0)))
    assert mom[i_far, j_mid] < 1e-3 * mom[i_ridge, j_mid]


def test_region_stats_classifies_by_reference():
    ref = np.zeros((10, 10))
    ref[0, :] = 100.0      # bright
    ref[1, :] = 20.0       # extended
    ref[2, :] = 5.0        # faint
    mom = ref * 0.9
    mom[5:, :] = -0.1      # off の薄い負のへこみ
    s = evaluation.region_stats(mom, ref, np.ones_like(ref, dtype=bool))
    assert s["bright"]["n_pixels"] == 10 and s["bright"]["flux_ratio"] == pytest.approx(0.9)
    assert s["extended"]["flux_ratio"] == pytest.approx(0.9)
    assert s["faint"]["flux_ratio"] == pytest.approx(0.9)
    assert s["off"]["flux_ratio"] is None
    assert s["off"]["n_pixels"] == 70
    assert s["off"]["mean_residual_kkms"] == pytest.approx(-0.1 * 50 / 70)


def test_deming_fit_recovers_slope():
    rng = np.random.default_rng(0)
    x_true = rng.uniform(0, 5, 20000)
    x = x_true + rng.normal(0, 0.2, x_true.size)
    y = 0.95 * x_true + 0.1 + rng.normal(0, 0.2, x_true.size)
    f = evaluation.deming_fit(x, y, 0.2, 0.2)
    assert f["a"] == pytest.approx(0.95, abs=0.01)
    assert f["b"] == pytest.approx(0.1, abs=0.03)
    # x に誤差がないとき(基準との比較)は y の x への最小二乗と同じ
    f0 = evaluation.deming_fit(x_true, y, 0.0, 0.2)
    a_ols = np.polyfit(x_true, y, 1)[0]
    assert f0["a"] == pytest.approx(a_ols, rel=1e-9)
    # 数が少ないときは None
    assert evaluation.deming_fit([1.0, 2.0], [1.0, 2.0], 0.1, 0.1)["a"] is None
